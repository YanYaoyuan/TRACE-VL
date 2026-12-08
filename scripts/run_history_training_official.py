"""Owned resource pipeline for the two NEW final1024 official OVO consumers.

Called once by the frozen training supervisor after final development evaluation.
Runs TRAIN smokes and CPU publication, then four Capacity workers followed by
four Protected workers. The separately registered complete-only scorer runs next.
No training, protocol changes, old-run writes or unrelated-process cleanup.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback

ARMS = ("capacity", "protected")


def need(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial-" + str(os.getpid()))
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def child_environment(config, devices):
    env = {key: value for key, value in os.environ.items() if key not in ("PYTHONPATH", "VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES")}
    env.update(PYTHONPATH=str(Path(config["source_root"]) / "src"), CUDA_VISIBLE_DEVICES=devices,
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_HUB_KERNELS="NO", TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1", WANDB_MODE="offline", TRACE_WANDB="0", TRACE_SWANLAB="0",
        CUBLAS_WORKSPACE_CONFIG=":4096:8")
    return env


def complete(folder, ids):
    expected = {hashlib.sha256(qid.encode()).hexdigest() + ".json" for qid in ids}
    need(len(ids) == len(set(ids)) == 3035
         and {path.name for path in (folder / "questions").glob("*.json")} == expected,
         "both_complete3035_populations_required_before_final_scoring")


def main(args):
    os.umask(0o077)
    sys.dont_write_bytecode = True
    repo = Path(__file__).resolve().parents[1]
    need(re.fullmatch(r"[a-f0-9]{40}", args.source_commit), "exact_official_pipeline_source_commit_required")
    evaluator_path = repo / "scripts/evaluate_history_training_official.py"
    for path in (Path(__file__).resolve(), evaluator_path, repo / "scripts/train_history_channel.py",
                 repo / "src/trace_vl/core_vlm/history_attention.py"):
        raw = subprocess.check_output(["git", "-C", str(repo), "show",
            args.source_commit + ":" + str(path.relative_to(repo))], timeout=60)
        need(path.read_bytes() == raw, "official_pipeline_dependency_differs_from_commit")
    evaluator = module_at("history_new_official_pipeline_adapter", evaluator_path)
    root = args.run_root.resolve()
    config, protocol, base = evaluator.authenticate(args.config, root)
    need(args.update == 1024 and config["training"]["updates"] == 1024, "both_new_final1024_checkpoints_required")
    resource = root / "private/official-pipeline"
    resource.mkdir(parents=True, exist_ok=True)
    with (resource / ".owner.lock").open("a") as owner:
        fcntl.flock(owner.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempt = resource / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + str(os.getpid()))
        attempt.mkdir()

        def status(phase, **extra):
            value = {"phase": phase, "unix": time.time(), "pid": os.getpid(), "source_commit": args.source_commit,
                "training_config_sha256": sha(args.config), "new_history_training_consumer": True,
                "partial_quality_read": False, "unrelated_processes_stopped": 0, **extra}
            write(resource / "status.json", value)
            print(json.dumps(value), flush=True)

        def interrupted(signum, _frame):
            raise KeyboardInterrupt("owned_official_pipeline_signal_" + str(signum))

        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)

        def run(name, commands, devices, timeout):
            children, began, heartbeat = [], time.monotonic(), time.monotonic()
            try:
                for i, command in enumerate(commands):
                    log = (attempt / (name + "-" + str(i) + ".private.log")).open("ab", buffering=0)
                    try:
                        child = subprocess.Popen(command, cwd=repo, env=child_environment(config, devices[i]),
                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    except BaseException:
                        log.close()
                        raise
                    children.append((child, log))
                write(attempt / (name + "-launch.json"), {"commands": commands, "devices": devices,
                    "child_pids": [p.pid for p, _ in children], "timeout_seconds": timeout})
                status(name, child_pids=[p.pid for p, _ in children], timeout_seconds=timeout)
                while True:
                    codes = [p.poll() for p, _ in children]
                    need(all(code in (None, 0) for code in codes), "owned_official_phase_failed_" + name)
                    if all(code == 0 for code in codes):
                        return
                    need(time.monotonic() - began < timeout, "owned_official_resource_timeout_" + name)
                    if time.monotonic() - heartbeat >= 30:
                        status(name, child_pids=[p.pid for p, _ in children], elapsed_seconds=time.monotonic() - began,
                            completed_questions={arm: len(list((root / "official" / arm / "questions").glob("*.json"))) for arm in ARMS})
                        heartbeat = time.monotonic()
                    time.sleep(1)
            finally:
                for child, log in children:
                    try:
                        if child.poll() is None:
                            need(os.getpgid(child.pid) == child.pid, "owned_official_child_process_group_required")
                            os.killpg(child.pid, signal.SIGTERM)
                            try:
                                child.wait(timeout=20)
                            except subprocess.TimeoutExpired:
                                os.killpg(child.pid, signal.SIGKILL)
                                child.wait(timeout=20)
                    finally:
                        log.close()

        try:
            # authenticate() checks paired training provenance; these calls also
            # hash each new checkpoint's actual optimizer/parameter files.
            for arm in ARMS:
                evaluator.checkpoint_metadata(args.config, config, root / "train" / arm / "checkpoint-001024", arm)
            for arm in ARMS:
                checkpoint = root / "train" / arm / "checkpoint-001024"
                smoke = root / "engineering/official-TRAIN-smoke" / arm
                command = [config["python"], "-B", str(evaluator_path), "--config", str(args.config),
                    "--run-root", str(root), "--checkpoint", str(checkpoint), "--arm", arm,
                    "--out", str(smoke), "--smoke", "--shards", "1", "--shard", "0", "--device", "cuda:0",
                    "--source-commit", args.source_commit]
                run("TRAIN-smoke-" + arm, [command], ["0"], 7200)
                evaluator.require_smoke(args.config, config, protocol, base, checkpoint, arm)
            frozen = base.frozen_modules(protocol)
            _adapter, dataset = base.population(protocol, frozen)
            ids = [d.decision_id for d in dataset.decisions]
            existing = {arm: {path.name: sha(path) for path in (root / "official" / arm / "questions").glob("*.json")} for arm in ARMS}
            write(attempt / "existing-unit-hashes.json", existing)
            for arm in ARMS:
                checkpoint = root / "train" / arm / "checkpoint-001024"
                common = [config["python"], "-B", str(evaluator_path), "--config", str(args.config), "--run-root", str(root),
                    "--checkpoint", str(checkpoint), "--arm", arm, "--out", str(root / "official" / arm), "--shards", "4",
                    "--source-commit", args.source_commit]
                run("CPU-publish-" + arm, [common + ["--publish-only", "--shard", "0"]], [""], 1800)
            for arm in ARMS:
                free = os.statvfs(root)
                need(free.f_bavail * free.f_frsize >= 20 * 2**30, "official_prediction_disk_floor20GiB_required")
                checkpoint = root / "train" / arm / "checkpoint-001024"
                common = [config["python"], "-B", str(evaluator_path), "--config", str(args.config), "--run-root", str(root),
                    "--checkpoint", str(checkpoint), "--arm", arm, "--out", str(root / "official" / arm), "--shards", "4",
                    "--source-commit", args.source_commit]
                run("official3035-" + arm,
                    [common + ["--shard", str(i), "--device", "cuda:0"] for i in range(4)],
                    [str(i) for i in range(4)], 172800)
                complete(root / "official" / arm, ids)
            for arm in ARMS:
                complete(root / "official" / arm, ids)
                need(all(sha(root / "official" / arm / "questions" / name) == pin for name, pin in existing[arm].items()),
                     "existing_new_official_immutable_unit_changed")
            write(resource / "completion.json", {"complete": True, "new_history_training_consumer": True,
                "both_complete3035": True, "quality_scored": False, "source_commit": args.source_commit,
                "training_config_sha256": sha(args.config), "scorer_runs_separately_after_both_populations": True})
            status("both3035-complete-ready-for-pinned-scorer", complete=True, quality_scored=False)
        except BaseException as error:
            (attempt / "error.private.txt").write_text(traceback.format_exc())
            status("held", passed=False, error_type=type(error).__name__)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--update", type=int, default=1024)
    parser.add_argument("--source-commit", required=True)
    main(parser.parse_args())
