"""Resume admitted r32 official QA with a longer resource deadline only.

This supervisor cannot train or change model/protocol bytes. The original pinned
evaluator owns immutable question validation and resumption; the original scorer
is invoked only after both complete 3035-question populations are present.
Launch this script externally after the old controller and its owned workers exit.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback

ARMS = ("capacity", "protected")
PACKAGE = "research_proposals/protected_state_r32_20261207"
RECOVERY = "private/eval-resume-20261208"


def need(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def write(path, value, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if immutable:
        if path.exists():
            need(path.read_text() == raw, "immutable_recovery_receipt_changed")
        else:
            with path.open("x") as stream:
                stream.write(raw)
        return
    temporary = path.with_name(path.name + ".partial-" + str(os.getpid()))
    temporary.write_text(raw)
    temporary.replace(path)


def source_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    need(spec is not None and spec.loader is not None, "pinned_source_loader_required")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def authenticate(args):
    """Only pinned standard-library metadata helpers run in this process."""
    stage, root = args.stage.resolve(), args.run_root.resolve()
    need(re.fullmatch(r"[0-9a-f]{40}", args.source_commit), "exact_original_source_commit_required")
    binding = read(stage / "stage-binding.json")
    manifest = read(stage / "bundle-manifest.json")
    bundle_sha = sha(stage / "bundle-manifest.json")
    need(binding.get("git_commit") == args.source_commit
         and binding.get("bundle_sha256") == bundle_sha
         and binding.get("stage") == str(stage) and binding.get("out") == str(root),
         "original_committed_stage_binding_required")
    need(manifest.get("source_only") is True and manifest.get("files"), "original_source_bundle_required")
    for name, expected in manifest["files"].items():
        relative = Path(name)
        need(not relative.is_absolute() and ".." not in relative.parts
             and (stage / relative).resolve().is_relative_to(stage)
             and sha(stage / relative) == expected, "original_stage_member_changed")
    original = subprocess.check_output(
        ["git", "-C", "/data/yyy/TRACE-VL", "show", args.source_commit + ":" + PACKAGE + "/bundle-manifest.json"],
        timeout=60)
    need(hashlib.sha256(original).hexdigest() == bundle_sha, "original_git_commit_bundle_differs")
    source_path = stage / "orchestration/protocol.json"
    source = read(source_path)
    need(binding.get("protocol_sha256") == sha(source_path)
         and binding.get("backend_contract_sha256") == source["backend_contract_sha256"],
         "original_source_protocol_binding_changed")
    controller = source_module(stage / "orchestration/controller.py", "r32_resume_pinned_contract")
    need(controller.verify_package(stage) == bundle_sha, "original_package_verification_failed")
    frozen = root / "private/protocol.frozen.json"
    entry = Path(source["evaluation"]["entry"])
    scorer = Path(source["evaluation"]["scorer"])
    need(str(entry) == "evaluation/evaluate_official.py"
         and str(scorer) == "evaluation/score_official.py", "unchanged_official_entrypoints_required")
    evaluator = source_module(stage / entry, "r32_resume_pinned_evaluator")
    protocol, admitted_sha = evaluator.authenticate(frozen)
    need(admitted_sha == bundle_sha and protocol["stage"] == str(stage)
         and protocol["training_root"] == str(root)
         and Path(protocol["source_root"]).resolve() == stage / "model"
         and protocol["training"]["updates"] == 1024
         and protocol["training"]["memory_cap_gib"] == 39
         and protocol["evaluation"]["shards"] == 4,
         "frozen_original_runtime_required")
    release = controller.verify_assets(protocol)
    audit = controller.paired_audit(protocol, root, 1024, release["id"])
    need(read(root / "paired-training-audit.json") == audit, "complete_canonical_paired_final_audit_required")
    runtime_protocol = {**protocol, "_path": str(frozen)}
    smoke_hashes = {}
    for arm in ARMS:
        cp = root / "train" / arm / "checkpoint-001024"
        run, receipt = evaluator.checkpoint_metadata(cp, arm, runtime_protocol)
        smoke_hashes[arm] = evaluator.require_smoke(runtime_protocol, arm, cp)
        smoke_path = evaluator.smoke_path(runtime_protocol, arm)
        smoke = read(smoke_path)
        need(smoke.get("quality_scored") is False and smoke.get("A_B_A_isolation_exact") is True
             and smoke.get("checkpoint_parameter_sha256") == receipt["adapter_sha256"]
             and smoke.get("training_run") == run["id"]
             and smoke.get("TRAIN_descriptor_sha256") == protocol["official_evaluation"]["TRAIN_descriptor_sha256"]
             == sha(protocol["official_evaluation"]["TRAIN_descriptor"])
             and smoke.get("runtime_proof_sha256") == sha(smoke_path.parent / "runtime-proof.json"),
             "complete_canonical_TRAIN_smoke_binding_required")
        cases = smoke.get("cases", [])
        fields = ("passed", "raw_tokens_EOS_exact", "first_all_vocab_exact", "cold_write_warm_hit",
                  "native_inputs_exact", "actual_frames_exact", "visual_features_exact",
                  "prefix_embeddings_exact", "MRoPE_exact")
        need(len(cases) == 4 and [case.get("case") for case in cases] == ["mc", "number", "yesno", "free64"]
             and all(all(case.get(key) is True for key in fields) for case in cases),
             "all_canonical_smoke_cases_and_parity_fields_required")
        proof = read(smoke_path.parent / "runtime-proof.json")
        need(proof.get("arm") == arm and proof.get("release_id") == release["id"]
             and proof.get("checkpoint") == receipt
             and proof.get("checkpoint_complete_sha256") == sha(cp / "complete.json")
             and proof.get("model_release_sha256") == sha(protocol["model_release"])
             and proof.get("new_operator_aware_checkpoint_loader") is True
             and proof.get("old_Runtime_constructor_called") is False
             and proof.get("source_runtime_sampling_unbound_only") is True
             and proof.get("shared_GPU_memory_cap_GiB") == 39,
             "original_operator_aware_smoke_runtime_required")
    identity = {"original_source_commit": args.source_commit, "stage": str(stage), "run_root": str(root),
        "bundle_sha256": bundle_sha, "protocol_sha256": sha(frozen),
        "paired_training_audit_sha256": sha(root / "paired-training-audit.json"),
        "model_release_id": release["id"], "smoke_sha256": smoke_hashes,
        "resume_supervisor_sha256": sha(__file__), "resource_only": True,
        "old_official_arm_timeout_seconds": protocol["timeouts"]["official_arm_seconds"],
        "resumed_official_arm_timeout_seconds": int(args.timeout_hours * 3600),
        "resumed_disk_floor_GiB": protocol["resources"]["minimum_official_second_arm_disk_GiB"],
        "disk_floor_reason": "Resume existing canonical feature cache; no fresh first-arm allocation reservation",
        "prewarm_script": str(args.prewarm_script.resolve()) if args.prewarm_script else None,
        "prewarm_script_sha256": sha(args.prewarm_script) if args.prewarm_script else None,
        "prewarm_CPU_workers_per_GPU": 8 if args.prewarm_script else 0,
        "prewarm_cost_included_in_external_resource_ledger": bool(args.prewarm_script),
        "public_QA_protocol_changed": False, "model_or_training_changed": False,
        "partial_quality_read": False, "unrelated_processes_stopped": 0, "GPU_cap_GiB": 39}
    return controller, protocol, frozen, stage / entry, stage / scorer, identity


def units(root, arm):
    folder = root / "official" / arm / "questions"
    return {path.name: sha(path) for path in folder.glob("*.json")}


def require_complete(root, arm):
    published = read(root / "official" / arm / "run.json")
    ids = published.get("ids", [])
    need(len(ids) == len(set(ids)) == 3035, "published_original3035_required")
    expected = {hashlib.sha256(value.encode()).hexdigest() + ".json": value for value in ids}
    folder = root / "official" / arm / "questions"
    need({p.name for p in folder.glob("*.json")} == set(expected), "complete_exact3035_units_required_before_score")
    for name, decision in expected.items():
        value = read(folder / name)
        need(value.get("run") == published["id"] and value.get("request_id") == decision,
             "complete_population_unit_identity_differs")


def main(args):
    os.umask(0o077)
    sys.dont_write_bytecode = True
    root = args.run_root.resolve()
    need(math.isfinite(args.timeout_hours) and 1 <= args.timeout_hours <= 168, "finite_resource_deadline_required")
    need(root.is_dir(), "existing_original_run_required")
    # The original controller must exit first. Never terminate a process found
    # by discovery, PID file, GPU use or an existing shard lock.
    with (root / ".controller.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        recovery = root / RECOVERY
        attempt = recovery / ("attempt-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + str(os.getpid()))
        attempt.mkdir(parents=True, exist_ok=False)

        def status(phase, **extra):
            value = {"phase": phase, "unix": time.time(), "pid": os.getpid(), "attempt": str(attempt),
                "supervisor": "r32-official-resource-resume-20261208", "resource_only": True,
                "original_source_commit": args.source_commit, "per_rank_cap_GiB": 39,
                "partial_quality_read": False, "unrelated_processes_stopped": 0, **extra}
            write(recovery / "status.json", value)
            write(root / "status.json", value)
            print(json.dumps(value), flush=True)

        def interrupted(signum, _frame):
            raise KeyboardInterrupt("owned_recovery_supervisor_signal_" + str(signum))

        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        try:
            status("authenticating-original-complete-run")
            controller, protocol, frozen, evaluate, scorer, identity = authenticate(args)
            write(recovery / "binding.json", identity, immutable=True)
            write(attempt / "launch.json", {**identity, "pid": os.getpid(), "started_unix": time.time()}, immutable=True)
            # Fail if an orphan of the old supervisor still owns a worker lock.
            for arm in ARMS:
                for shard in range(4):
                    path = root / "official" / arm / (".shard-" + str(shard) + ".lock")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("a") as shard_lock:
                        fcntl.flock(shard_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            existing = {arm: units(root, arm) for arm in ARMS}
            write(attempt / "existing-unit-sha256.json", existing, immutable=True)

            def run(name, commands, timeout, devices):
                children = []
                began = heartbeat = time.monotonic()
                try:
                    for i, command in enumerate(commands):
                        log = (attempt / (name + "-" + str(i) + ".private.log")).open("ab", buffering=0)
                        try:
                            child = subprocess.Popen(command, cwd=args.stage.resolve(),
                                env=controller.clean_env(protocol, devices[i]), stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                        except BaseException:
                            log.close()
                            raise
                        children.append((child, log))
                    write(attempt / (name + "-launch.json"), {"commands": commands, "devices": devices,
                        "child_pids": [p.pid for p, _ in children], "timeout_seconds": timeout,
                        "started_unix": time.time()}, immutable=True)
                    status(name, child_pids=[p.pid for p, _ in children], timeout_seconds=timeout)
                    while True:
                        codes = [p.poll() for p, _ in children]
                        need(all(code in (None, 0) for code in codes), "owned_evaluation_child_failed_" + name)
                        if all(code == 0 for code in codes):
                            return
                        need(time.monotonic() - began < timeout, "owned_evaluation_resource_timeout_" + name)
                        if time.monotonic() - heartbeat >= 30:
                            status(name, child_pids=[p.pid for p, _ in children], child_exit_codes=codes,
                                elapsed_seconds=time.monotonic() - began,
                                completed_questions={arm: len(list((root / "official" / arm / "questions").glob("*.json"))) for arm in ARMS})
                            heartbeat = time.monotonic()
                        time.sleep(1)
                finally:
                    for child, log in children:
                        try:
                            if child.poll() is None:
                                need(os.getpgid(child.pid) == child.pid, "owned_evaluation_group_required")
                                os.killpg(child.pid, signal.SIGTERM)
                                try:
                                    child.wait(timeout=20)
                                except subprocess.TimeoutExpired:
                                    os.killpg(child.pid, signal.SIGKILL)
                                    child.wait(timeout=20)
                        finally:
                            log.close()

            if args.prewarm_script:
                prewarm = args.prewarm_script.resolve()
                need(prewarm.is_file() and sha(prewarm) == identity["prewarm_script_sha256"],
                     "bound_external_prewarm_source_changed")
                status("canonical-visual-prewarm-resource-preflight", **controller.shared_capacity(protocol),
                       **controller.official_disk_capacity(protocol, False))
                commands = [[protocol["python"], "-B", str(prewarm), "--stage", str(args.stage.resolve()),
                    "--run-root", str(root), "--gpu", "cuda:0", "--workers", "8", "--shards", "4",
                    "--shard", str(i), "--memory-cap-gib", "39"] for i in range(4)]
                started_unix = time.time()
                run("canonical-visual-prewarm-4GPU-32CPU", commands, int(args.timeout_hours * 3600),
                    [str(i) for i in range(4)])
                prewarm_receipts = {}
                for i in range(4):
                    folder = root / "resources/exact-prewarm-20261208-001" / ("shard-" + str(i))
                    bound = read(folder / "identity.json")
                    smoke = read(folder / "TRAIN-smoke-ok.json")
                    complete = read(folder / "complete.json")
                    need(bound.get("script_sha256") == identity["prewarm_script_sha256"]
                         and bound.get("base_commit") == args.source_commit
                         and bound.get("package_sha256") == identity["bundle_sha256"]
                         and bound.get("protocol_sha256") == identity["protocol_sha256"]
                         and bound.get("shards") == 4 and bound.get("shard") == i
                         and bound.get("workers") == 8 and bound.get("memory_cap_GiB") == 39
                         and bound.get("quality_scored") is False
                         and bound.get("changed_pixels_PTS_sampling") is False
                         and bound.get("original_QA_records_modified") is False,
                         "complete_prewarm_source_and_resource_binding_required")
                    need(smoke.get("identity") == bound and smoke.get("passed") is True
                         and smoke.get("engineering_only") is True
                         and smoke.get("benchmark_questions_read") == 0
                         and smoke.get("quality_scored") is False
                         and smoke.get("pixels_PTS_resolved_audit_exact") is True
                         and smoke.get("canonical_native_features_exact") is True
                         and smoke.get("cold_write_warm_hit") is True,
                         "complete_prewarm_TRAIN_exactness_required")
                    need(complete.get("complete") is True and complete.get("passed") is True
                         and complete.get("limited_run") is False
                         and complete.get("all_fixed_shard_decisions_scanned") is True
                         and complete.get("identity_sha256") == sha(folder / "identity.json")
                         and complete.get("TRAIN_smoke_sha256") == sha(folder / "TRAIN-smoke-ok.json")
                         and complete.get("quality_scored") is False
                         and complete.get("original_QA_records_modified") is False
                         and complete.get("original_QA_timing_scope_unchanged") is True
                         and complete.get("external_cost_required_in_results") is True,
                         "full_fixed_shard_prewarm_completion_required")
                    prewarm_receipts[str(i)] = sha(folder / "complete.json")
                write(attempt / "prewarm-resource-ledger.json", {
                    "complete": True, "resource_only": True, "script_sha256": sha(prewarm),
                    "started_unix": started_unix, "finished_unix": time.time(), "GPUs": 4,
                    "CPU_workers_per_GPU": 8, "GPU_cap_GiB": 39,
                    "per_shard_complete_sha256": prewarm_receipts,
                    "scope": "Separate canonical visual materialization before either official timed warm-request arm",
                    "public_QA_protocol_changed": False}, immutable=True)


            for arm in ARMS:
                base = [protocol["python"], "-B", str(evaluate), "--protocol", str(frozen),
                    "--checkpoint", str(root / "train" / arm / "checkpoint-001024"),
                    "--arm", arm, "--out", str(root / "official" / arm), "--shards", "4"]
                status("resume-disk-preflight-" + arm, **controller.official_disk_capacity(protocol, False))
                run("publish-official-run-" + arm, [base + ["--publish-only", "--shard", "0"]], 300, [""])
                status("resume-GPU-preflight-" + arm, **controller.shared_capacity(protocol))
                run("official3035-" + arm,
                    [base + ["--shard", str(i), "--device", "cuda:0"] for i in range(4)],
                    int(args.timeout_hours * 3600), [str(i) for i in range(4)])
                require_complete(root, arm)
            for arm in ARMS:
                require_complete(root, arm)
                after = units(root, arm)
                need(all(after.get(name) == pin for name, pin in existing[arm].items()),
                     "immutable_existing_question_unit_changed")
            run("complete-paired-official-score", [[protocol["python"], "-B", str(scorer),
                "--protocol", str(frozen), "--root", str(root), "--out", str(root / "official-report.json")]],
                protocol["timeouts"]["score_seconds"], [""])
            report = read(root / "official-report.json")
            need(report.get("complete") is True and report.get("decisions_per_arm") == 3035,
                 "both_complete3035_official_report_required")
            write(recovery / "completion.json", {**identity, "complete": True, "passed": True,
                "official_report_sha256": sha(root / "official-report.json"),
                "decisions_per_arm": 3035, "existing_question_units_preserved": True}, immutable=True)
            status("complete", passed=True, decisions_per_arm=3035)
        except BaseException as error:
            (attempt / "error.private.txt").write_text(traceback.format_exc())
            status("held", passed=False, error_type=type(error).__name__,
                   hold_code=str(error) if isinstance(error, (ValueError, KeyboardInterrupt)) else "inspect_private_logs")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--source-commit", required=True, help="Original stage-binding Git commit, not recovery-script commit")
    parser.add_argument("--timeout-hours", type=float, default=48)
    parser.add_argument("--prewarm-script", type=Path, help="Bound resource-only canonical feature prewarm script")
    main(parser.parse_args())
