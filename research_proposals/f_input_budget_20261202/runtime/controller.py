"""Bounded autonomous TRAIN admission, then complete frozen-F budget stress."""
import argparse
import csv
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback

from contract import ARMS, authenticate_package, complete_populations, read, require, sha, validate_binding, write
from prepare_smoke import prepare

PYTHON = "/data/yyy/TRACE-VL/.venv/bin/python"
BASE = {"USE_HUB_KERNELS": "NO", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
    "TRACE_WANDB": "0", "TRACE_SWANLAB": "0", "WANDB_MODE": "offline", "PYTHONUNBUFFERED": "1",
    "PYTHONDONTWRITEBYTECODE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}


def wait_free():
    deadline = time.monotonic() + 60
    while True:
        rows = list(csv.reader(subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free,name",
            "--format=csv,noheader,nounits"], text=True, timeout=20).splitlines()))
        idle = not subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,process_name",
            "--format=csv,noheader"], text=True, timeout=20).strip()
        if (len(rows) == 4 and {int(r[0]) for r in rows} == {0, 1, 2, 3}
                and all("A100" in r[2] and int(r[1]) >= 30720 for r in rows) and idle):
            return
        require(time.monotonic() < deadline, "four_free_A100s_required_no_unrelated_process_will_be_stopped")
        time.sleep(3)


def stop_owned(child):
    if child.poll() is not None:
        return
    try:
        require(os.getpgid(child.pid) == child.pid, "owned_group_not_established")
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            if child.poll() is None and os.getpgid(child.pid) == child.pid:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=15)
    except ProcessLookupError:
        pass


def batch(jobs, timeout, logs, package):
    children = []
    start = time.monotonic()
    try:
        for name, command, env in jobs:
            handle = (logs / (name + ".private.log")).open("ab", buffering=0)
            child = subprocess.Popen(command, cwd=package, env=env, stdin=subprocess.DEVNULL,
                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            children.append((child, handle))
        while True:
            codes = [child.poll() for child, _ in children]
            require(all(code in (None, 0) for code in codes), "owned_worker_failed_private_log_written")
            if all(code == 0 for code in codes):
                return
            require(time.monotonic() - start < timeout, "bounded_owned_worker_timeout")
            time.sleep(2)
    finally:
        for child, handle in children:
            stop_owned(child)
            handle.close()


def main():
    os.umask(0o077)
    def stopped(_signal, _frame):
        raise KeyboardInterrupt("controller_stop_requested")
    signal.signal(signal.SIGTERM, stopped)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "binding", "manifest", "media-index"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    package, protocol, package_sha = authenticate_package()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".controller.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    logs = root / "private-logs"
    logs.mkdir(exist_ok=True)
    binding = {"package_sha256": package_sha, "protocol_sha256": sha(package / "protocol.json"),
        "root": str(root), "data_binding_path": str(args.binding.resolve()),
        "manifest_path": str(args.manifest.resolve()), "media_index_path": str(args.media_index.resolve())}
    if (root / "controller-binding.json").exists():
        require(read(root / "controller-binding.json") == binding, "controller_binding_changed")
    else:
        write(root / "controller-binding.json", binding)
    def status(phase, **extra):
        value = {"phase": phase, "updated_unix": time.time(), "package_sha256": package_sha,
            "partial_quality_read": False, **extra}
        write(root / "controller-status.json", value)
        print(__import__("json").dumps(value), flush=True)
    env = {**os.environ, **BASE, "PYTHONPATH": str(Path(protocol["source_root"]) / "src")}
    def job(arm, gpu, *, smoke=False, shard=0):
        data = root / "TRAIN-fixture"
        command = [PYTHON, "-B", str(package / "evaluate.py"), "--arm", arm,
            "--binding", str(data / "binding.json" if smoke else args.binding),
            "--manifest", str(data / "train.jsonl" if smoke else args.manifest),
            "--media-index", str(data / "media-index.json" if smoke else args.media_index),
            "--out", str(root / ("smoke" if smoke else "eval") / arm),
            "--feature-cache", str(root / ("smoke-features" if smoke else "features")),
            "--shards", "1" if smoke else "4", "--shard", str(shard), "--device", "cuda:0"]
        if smoke:
            command.append("--smoke")
        return ("smoke-" + arm if smoke else f"eval-{arm}-{shard}", command,
            {**env, "CUDA_VISIBLE_DEVICES": str(gpu)})
    try:
        status("CPU-contracts-before-any-model")
        batch([("CPU-contracts", [PYTHON, "-B", "-m", "unittest", "-q", "test_contract"],
            {**env, "CUDA_VISIBLE_DEVICES": ""})], 300, logs, package)
        write(root / "CPU-contracts.json", {"passed": True, "package_sha256": package_sha,
            "contracts": 8, "project_or_model_imported": False})
        status("preparing-one-existing-TRAIN-fixture")
        prepare(root / "TRAIN-fixture")
        smoke_jobs = []
        for gpu, arm in enumerate(ARMS):
            receipt = root / "smoke" / arm / "smoke-ok.json"
            if receipt.exists():
                value = read(receipt)
                require(value.get("passed") is True and value.get("engineering_only") is True
                        and value.get("package_sha256") == package_sha, "existing_TRAIN_smoke_identity_differs")
            else:
                smoke_jobs.append(job(arm, gpu, smoke=True))
        if smoke_jobs:
            status("four-arm-TRAIN-engineering-only")
            wait_free()
            batch(smoke_jobs, 1800, logs, package)
        require(all(read(root / "smoke" / arm / "smoke-ok.json").get("passed") is True for arm in ARMS),
                "all_four_TRAIN_geometry_admissions_required")
        write(root / "all-four-smoke-ok.json", {"complete": True, "passed": True,
            "engineering_only": True, "package_sha256": package_sha,
            "arms": {arm: read(root / "smoke" / arm / "smoke-ok.json") for arm in ARMS}})
        if args.smoke_only:
            status("TRAIN-engineering-complete-no-quality-run")
            return
        status("waiting-documented-lineage-qualified-cohort-GPUs-released")
        deadline = time.monotonic() + 21600
        while not args.binding.is_file():
            data_status = args.binding.parent / "status.json"
            require(not data_status.is_file() or read(data_status).get("phase") != "held",
                    "cohort_preparation_held_see_private_log")
            require(time.monotonic() < deadline, "bounded_six_hour_data_wait_exhausted")
            time.sleep(5)
        validate_binding(args.binding, args.manifest, args.media_index)
        for arm in ARMS:
            status("complete-development-population", arm=arm)
            wait_free()
            batch([job(arm, gpu, shard=gpu) for gpu in range(4)], 21600, logs, package)
        complete_populations(root, args.binding, package_sha)
        status("all-four-populations-complete-before-quality")
        final = root / "final-report.json"
        if not final.exists():
            command = [PYTHON, "-B", str(package / "finalize.py"), "--root", str(root),
                "--binding", str(args.binding), "--manifest", str(args.manifest),
                "--media-index", str(args.media_index), "--out", str(final)]
            batch([("final-CPU-analysis", command, {**env, "CUDA_VISIBLE_DEVICES": ""})], 300, logs, package)
        require(read(final).get("complete") is True and read(final).get("package_sha256") == package_sha,
                "completed_final_report_required")
        status("complete", all_four_complete=True, final_report_sha256=sha(final), automatic_training=False)
    except BaseException as error:
        (logs / "controller-error.private.txt").write_text(traceback.format_exc())
        status("held-or-failed", error_type=type(error).__name__, private_error_log_written=True)
        raise


if __name__ == "__main__":
    main()
