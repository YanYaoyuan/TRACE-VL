"""Finite complete-input -> idle-GPU -> full-population official evaluation queue.

Stdlib-only controller. No model, project, benchmark labels or partial answers
are imported/read here. Model work is delegated only to the frozen runner.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import threading
import time
import traceback

POLICY = "official-complete-inputs-idle-four-GPU-full-evaluation-v1"
RUNTIME = "official_full_history_runner_20261203"
COMPOSER = "official_ovo_input_composition_20261203"
PACKAGE = "official_full_eval_pipeline_20261203"
SUBJECTS = ("full_full", "grid_full", "original4b_full")
MODEL_PYTHON = "/data/yyy/TRACE-VL/.venv/bin/python"
CPU_PYTHON = "/usr/bin/python3"
CPU_ROOT = Path("/data/yyy/tracevl-runs/official-eval-cpu-20261203-001")
ORDINARY_ROOT = Path("/nas-data/vlm/yyy/tracevl-official-inputs/ovo-moviepy-20261203-001")
HELD_ROOT = Path("/data/yyy/tracevl-runs/official-ovo-held-moviepy-inputs-20261202-001")
ADMISSION_ROOT = Path("/data/yyy/tracevl-runs/official-full-history-admission-control-20261203-001")
CONFIG = ADMISSION_ROOT / "runtime-config.json"
MODEL_ADMISSION = ADMISSION_ROOT / "model-admission/admission-receipt.json"
MODEL_CONTROL = ADMISSION_ROOT / "export/admission-control-receipt.json"
CONFIG_SHA = "aaea8fa65b956f931d27608101fee6c49ee17182b6dce73c54e0547c750b1d98"
MODEL_ADMISSION_SHA = "61fd5aa5dc247051bd7c85b8a29b61338b6520fe01d7f14b4ba9b6381204a16d"
MODEL_CONTROL_SHA = "e73490e99a63ad9871fc569605921de4914405d8dcf30446fca60a9359860e08"
PRODUCER_SHA = "fe2856170b0b56f0b09880e524c4c5649d95803529194bcb1d850c170a985e25"
PRODUCER_MANIFEST_SHA = "51b55ef6078a8ef61168078a845f1cba5bdc1fc71b9ff80bc729a528b662cd0c"
CPU_CONTROL_MANIFEST_SHA = "1ecf48e93f3475eca8e39957f5c67e7758a49c4418e795e2779dd8abe657b8bb"
ANNOTATION = "/nas-data/vlm/data/OVO_Bench/ovo_bench_new.json"
ANNOTATION_SHA = "dc4a90daf26764dc8ab8b228ea4af864ba2ea50c2833ead8c9af6573f78ccf97"
ADAPTER = "/data/yyy/tracevl-official-protocol-prep-20261201-001/source/ovo"
MAX_WAIT = 7 * 24 * 3600
START_BYTES, RESERVE_BYTES = 160 * (1 << 30), 80 * (1 << 30)


def need(value, code):
    if not value:
        raise ValueError(code)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write(path, value, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if immutable:
        if path.exists():
            need(path.read_text() == raw, "immutable_pipeline_evidence_changed")
        else:
            with path.open("x") as stream:
                stream.write(raw)
    else:
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(raw)
        temporary.replace(path)


def verify_sources(root):
    root = Path(root)
    value = read(root / "source-manifest.json")
    need(value.get("source_only") is True and value.get("files"), "source_only_complete_package_required")
    for name, expected in value["files"].items():
        need(Path(name).name == name and re.fullmatch(r"[0-9a-f]{64}", expected)
             and sha(root / name) == expected, "staged_package_source_changed")
    return sha(root / "source-manifest.json")


def clean_env(gpu=None):
    value = {key: item for key, item in os.environ.items() if key not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    value.update(CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu), PYTHONDONTWRITEBYTECODE="1",
                 PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                 USE_HUB_KERNELS="NO", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                 FFMPEG_BINARY="/usr/bin/ffmpeg", IMAGEIO_FFMPEG_EXE="/usr/bin/ffmpeg",
                 WANDB_MODE="offline", TRACE_WANDB="0", TRACE_SWANLAB="0", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    return value


def validate_model_evidence(runtime):
    need(sha(CONFIG) == CONFIG_SHA and sha(MODEL_ADMISSION) == MODEL_ADMISSION_SHA
         and sha(MODEL_CONTROL) == MODEL_CONTROL_SHA, "actual_passed_model_admission_bytes_changed")
    config, model, control = read(CONFIG), read(MODEL_ADMISSION), read(MODEL_CONTROL)
    runtime_sha = verify_sources(runtime)
    need(model.get("complete") is True and model.get("passed") is True and model.get("engineering_only") is True
         and model.get("benchmark_questions_read") == 0 and model.get("quality_scored") is False
         and model.get("package_sha256") == runtime_sha and model.get("protocol_sha256") == CONFIG_SHA
         and set(model.get("subjects", {})) == set(SUBJECTS)
         and all(item.get("passed") is True for item in model["subjects"].values())
         and control.get("complete") is True and control.get("passed") is True
         and control.get("model_admission_receipt_sha256") == MODEL_ADMISSION_SHA
         and control.get("runtime_config_sha256") == CONFIG_SHA
         and control.get("package_manifests_sha256", {}).get(RUNTIME) == runtime_sha
         and control.get("benchmark_inference_launched") is False and control.get("benchmark_quality_scored") is False
         and config.get("subjects") == list(SUBJECTS), "matching_three_subject_TRAIN_admission_required")
    return {"runtime_manifest_sha256": runtime_sha, "protocol_sha256": CONFIG_SHA,
            "model_admission_sha256": MODEL_ADMISSION_SHA, "model_control_sha256": MODEL_CONTROL_SHA}


def cpu_binding_identity():
    path = CPU_ROOT / "private/control-binding.json"
    value = read(path)
    need(value.get("control_manifest_sha256") == CPU_CONTROL_MANIFEST_SHA
         and value.get("producer_manifest_sha256") == PRODUCER_MANIFEST_SHA
         and value.get("control_out") == str(CPU_ROOT) and value.get("production_out") == str(ORDINARY_ROOT),
         "actual_running_CPU_controller_binding_changed")
    return sha(path)


def validate_full_CPU_receipt(control, production, *, binding_sha):
    need(control.get("complete") is True and control.get("passed") is True and control.get("phase") == "full"
         and control.get("binding_sha256") == binding_sha
         and control.get("control_manifest_sha256") == CPU_CONTROL_MANIFEST_SHA
         and control.get("producer_manifest_sha256") == PRODUCER_MANIFEST_SHA
         and control.get("status_counts") == {"qualified": 3033, "pending_original_source_hold": 2}
         and control.get("workers_requested") == 32 and control.get("models_or_GPUs_used") is False,
         "bound_full_CPU_completion_required")
    slots = production.get("worker_CPU_slots_used")
    need(production.get("complete_population_retained") is True
         and production.get("all_ordinary_source_clips_qualified") is True
         and production.get("all_official_clips_qualified") is False
         and production.get("status_counts") == {"qualified": 3033, "pending_original_source_hold": 2}
         and production.get("ordinary_source_decisions") == 3033
         and production.get("population", {}).get("counts", {}).get("decisions") == 3035
         and production.get("population", {}).get("counts", {}).get("sources") == 644
         and production.get("producer_sha256") == PRODUCER_SHA and production.get("workers_requested") == 32
         and production.get("admission_sha256") == control.get("clock_receipt_sha256")
         and type(slots) is int and 1 <= slots <= 32 and production.get("distinct_worker_CPU_slots") == slots
         and production.get("actual_worker_CPU_affinity_verified_before_encoding") is True
         and production.get("source_or_decision_exclusions") == 0
         and production.get("original_source_holds_waived") is False
         and production.get("models_or_GPUs_used") is False and production.get("official_quality_result") is False,
         "complete3033_ordinary_plus_two_original_holds_required")


def load_completed_CPU(binding_sha):
    path = CPU_ROOT / "export/full-completion.json"
    if not path.exists():
        return None
    control = read(path)
    name = control.get("production_receipt_filename", "")
    need(re.fullmatch(r"production-receipt-[0-9a-f]{64}\.json", name), "safe_complete_production_receipt_required")
    actual = ORDINARY_ROOT / "export" / name
    need(sha(actual) == control.get("production_receipt_sha256"), "complete_production_receipt_bytes_changed")
    production = read(actual)
    need(actual.stem == "production-receipt-" + digest(production), "complete_production_receipt_self_identity_differs")
    validate_full_CPU_receipt(control, production, binding_sha=binding_sha)
    return {"control_receipt_sha256": sha(path), "production_receipt_sha256": sha(actual),
            "ordinary_decisions": 3033, "original_held_decisions_preserved": 2}


def validate_manifest(path, receipt, *, runtime_sha):
    value = read(path)
    entries = value.get("descriptors", [])
    need(receipt.get("complete") is True and receipt.get("passed") is True
         and receipt.get("ordinary_decisions") == 3033 and receipt.get("held_decisions") == 2
         and receipt.get("all_original_decisions_retained") == 3035
         and receipt.get("input_manifest_sha256") == sha(path)
         and receipt.get("runtime_manifest_sha256") == runtime_sha and receipt.get("protocol_sha256") == CONFIG_SHA
         and value.get("schema") == "official-ovo-encoded-input-manifest-v1" and value.get("complete") is True
         and value.get("annotation_sha256") == ANNOTATION_SHA
         and value.get("id") == digest({key: item for key, item in value.items() if key != "id"})
         and len(entries) == 3035 and len({item.get("decision_id") for item in entries}) == 3035,
         "sealed_complete3035_composition_required")
    for item in entries:
        need(set(item) == {"decision_id", "path", "sha256"} and isinstance(item["decision_id"], str)
             and Path(item["path"]).is_absolute() and sha(item["path"]) == item["sha256"],
             "complete_descriptor_artifact_changed")
    return [item["decision_id"] for item in entries]


def gpu_snapshot(device_text, apps_text):
    rows = [row.strip().split(",") for row in device_text.splitlines() if row.strip()]
    need(len(rows) == 4 and all(len(row) == 3 and "A100" in row[2] for row in rows)
         and {int(row[0]) for row in rows} == set(range(4)), "four_original_A100_devices_required")
    apps = [line.strip() for line in apps_text.splitlines() if line.strip()]
    free = {int(row[0]): int(row[1]) for row in rows}
    return {"all_four_idle": not apps and all(value >= 30720 for value in free.values()),
            "compute_application_count": len(apps), "free_mib_by_gpu": free,
            "unowned_processes_stopped": 0}


def validate_CPU_log(text, minimum):
    matches = re.findall(r"\bRan (\d+) tests? in\b", text)
    need(len(matches) == 1 and int(matches[0]) >= minimum and re.search(r"(?m)^OK\s*$", text),
         "actual_A100_stdlib_contract_execution_required")
    return int(matches[0])


def stop_owned(child, pgid):
    need(type(pgid) is int and pgid > 1 and pgid == child.pid and pgid != os.getpgrp(), "captured_owned_group_required")
    def send(sig):
        try:
            current = os.getpgid(child.pid)
        except ProcessLookupError:
            current = None
        need(not (child.returncode is not None and current is not None), "owned_child_PID_reused")
        need(current is None or current == pgid, "owned_child_group_changed")
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            pass
    send(signal.SIGTERM)
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    send(signal.SIGKILL)
    child.wait(timeout=10)


def validate_subject_identity(run, subject, ids, *, manifest_sha, runtime_sha):
    need(run.get("subject") == subject and len(run.get("ids", [])) == 3035
         and set(run["ids"]) == set(ids) and run.get("package_sha256") == runtime_sha
         and run.get("protocol_sha256") == CONFIG_SHA and run.get("admission_sha256") == MODEL_ADMISSION_SHA
         and run.get("input_manifest_sha256") == manifest_sha
         and run.get("id") == digest({key: item for key, item in run.items() if key != "id"}),
         "complete_bound_subject_run_identity_required")


def published_subject_ready(path, subject, ids, *, manifest_sha, runtime_sha):
    # The frozen runner writes this shared immutable JSON before acquiring a
    # per-shard lock. Launch shard0 alone until its complete identity is visible.
    try:
        run = read(path)
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    validate_subject_identity(run, subject, ids, manifest_sha=manifest_sha, runtime_sha=runtime_sha)
    return True


def complete_populations(root, ids, *, manifest_sha, runtime_sha):
    expected = {hashlib.sha256(key.encode()).hexdigest() + ".json" for key in ids}
    counts = {}
    for subject in SUBJECTS:
        folder = Path(root) / subject
        run = read(folder / "run.json")
        validate_subject_identity(run, subject, ids, manifest_sha=manifest_sha, runtime_sha=runtime_sha)
        need({path.name for path in (folder / "questions").glob("*.json")} == expected,
             "all_three_complete3035_populations_required_before_score")
        counts[subject] = 3035
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    stage, out = args.stage_root.resolve(), args.out.resolve()
    binding = read(stage / "stage-binding.json")
    need(binding.get("policy") == POLICY and binding.get("out") == str(out), "exact_staged_pipeline_binding_required")
    packages = {name: stage / "benchmarks" / name for name in (RUNTIME, COMPOSER, PACKAGE)}
    need({name: verify_sources(path) for name, path in packages.items()} == binding["package_manifests_sha256"],
         "complete_staged_package_bindings_changed")
    proof = validate_model_evidence(packages[RUNTIME])
    need(proof == binding["model_evidence"] and cpu_binding_identity() == binding["CPU_binding_sha256"],
         "pinned_external_admission_or_running_CPU_binding_changed")
    checks = read(out / "A100-CPU-contracts.json")
    need(checks.get("passed") is True and checks.get("binding_sha256") == sha(stage / "stage-binding.json")
         and checks.get("pipeline_tests", 0) >= 6 and checks.get("composer_tests", 0) >= 7,
         "actual_bound_A100_pipeline_and_composer_contracts_required")
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".pipeline.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    active_path = out / "private/active-children.json"
    if active_path.exists():
        for old in read(active_path).get("children", []):
            cmdline = Path("/proc") / str(old["pid"]) / "cmdline"
            if cmdline.exists() and cmdline.read_bytes() == b"\0".join(part.encode() for part in old["command"]) + b"\0":
                raise ValueError("live_previous_owned_child_requires_review_no_duplicate")
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda _s, _f: stop.set())
    signal.signal(signal.SIGINT, lambda _s, _f: stop.set())
    began, deadline = time.monotonic(), time.monotonic() + MAX_WAIT
    def publish(phase, **extra):
        write(out / "status.json", {"policy": POLICY, "phase": phase, "updated_unix": time.time(),
              "pid": os.getpid(), "git_commit": binding["git_commit"], "partial_quality_read": False,
              "unowned_processes_stopped": 0, **extra})
    def disk(start=False):
        need(shutil.disk_usage(out).free >= (START_BYTES if start else RESERVE_BYTES),
             "local_feature_disk_start_or_reserve_guard")
    def waiting():
        need(not stop.is_set(), "owned_pipeline_stop_requested")
        need(time.monotonic() < deadline, "bounded_seven_day_dependency_wait_exhausted")
        disk()
        stop.wait(30)
    def run(phase, commands, *, cwd, timeout, gpu=False, publication=None):
        children, logs = [], []
        started = time.monotonic()
        try:
            for index, command in enumerate(commands):
                need(not stop.is_set(), "owned_pipeline_stop_requested")
                path = out / "private/logs" / (str(time.time_ns()) + "-" + phase + "-" + str(index) + ".log")
                path.parent.mkdir(parents=True, exist_ok=True)
                log = path.open("xb")
                logs.append(log)
                child = subprocess.Popen(command, cwd=cwd, env=clean_env(index if gpu else None),
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                children.append((child, child.pid, command, path))
                write(active_path, {"children": [{"pid": process.pid, "pgid": pgid, "command": cmd,
                      "phase": phase, "log": str(logpath)} for process, pgid, cmd, logpath in children]})
                if gpu and index == 0:
                    need(publication is not None, "shard0_publication_binding_required")
                    marker_deadline = time.monotonic() + 120
                    while True:
                        need(not stop.is_set(), "owned_pipeline_stop_requested")
                        need(child.poll() in (None, 0), "shard0_failed_before_shared_identity_publication")
                        disk()
                        if published_subject_ready(**publication):
                            break
                        need(time.monotonic() < marker_deadline, "bounded_shard0_identity_publication_timeout")
                        stop.wait(.25)
            last_status = 0.
            while any(child.poll() is None for child, _pgid, _cmd, _path in children):
                need(not stop.is_set(), "owned_pipeline_stop_requested")
                need(time.monotonic() - started < timeout, "bounded_owned_phase_timeout")
                need(all(child.returncode in (None, 0) for child, _pgid, _cmd, _path in children),
                     "owned_evaluation_child_failed_see_private_log")
                disk()
                if time.monotonic() - last_status >= 30:
                    publish(phase, running=True, owned_children=len(children))
                    last_status = time.monotonic()
                stop.wait(1)
            need(all(child.returncode == 0 for child, _pgid, _cmd, _path in children),
                 "owned_phase_failed_see_private_log")
        finally:
            cleanup_errors, still_owned = [], []
            for child, pgid, _command, _path in children:
                try:
                    stop_owned(child, pgid)
                except Exception as error:
                    cleanup_errors.append(type(error).__name__)
                    still_owned.append({"pid": child.pid, "pgid": pgid, "command": _command,
                                        "phase": phase, "log": str(_path)})
            write(active_path, {"children": still_owned})
            for log in logs:
                log.close()
            need(not cleanup_errors, "owned_child_cleanup_incomplete_see_active_metadata")
        return [{"log": str(path), "log_sha256": sha(path), "exit_code": child.returncode}
                for child, _pgid, _cmd, path in children]
    def wait_GPUs():
        while True:
            need(not stop.is_set(), "owned_pipeline_stop_requested")
            devices = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free,name", "--format=csv,noheader,nounits"],
                                               text=True, timeout=20)
            apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                                            text=True, timeout=20)
            snapshot = gpu_snapshot(devices, apps)
            publish("waiting-for-all-four-idle-A100s", **snapshot)
            if snapshot["all_four_idle"]:
                disk(start=True)
                return
            waiting()
    try:
        disk(start=True)
        publish("waiting-for-complete-bound-ordinary-inputs")
        while True:
            completed = load_completed_CPU(binding["CPU_binding_sha256"])
            if completed is not None:
                write(out / "private/verified-CPU-full-completion.json", completed, immutable=True)
                break
            status = read(CPU_ROOT / "status.json")
            production_status = read(ORDINARY_ROOT / "status.json")
            need(status.get("phase") != "held" and production_status.get("status_counts", {}).get("held", 0) == 0,
                 "ordinary_input_production_held_see_its_owned_private_logs")
            need(status.get("phase") != "full-complete", "terminal_CPU_completion_receipt_missing")
            publish("waiting-for-complete-bound-ordinary-inputs", CPU_phase=status.get("phase"),
                    ordinary_status_counts=production_status.get("status_counts", {}))
            waiting()
        composition = out / "input-composition"
        manifest, composition_receipt = composition / "inputs.private.json", composition / "export/composition-receipt.json"
        if not composition_receipt.exists():
            run("composing-all3035-qualified-encoded-inputs", [[CPU_PYTHON, "-B", str(packages[COMPOSER] / "compose.py"),
                "--runtime-dir", str(packages[RUNTIME]), "--protocol", str(CONFIG),
                "--ordinary-root", str(ORDINARY_ROOT), "--held-root", str(HELD_ROOT), "--out", str(composition)]],
                cwd=packages[COMPOSER], timeout=24 * 3600)
        ids = validate_manifest(manifest, read(composition_receipt), runtime_sha=proof["runtime_manifest_sha256"])
        for subject in SUBJECTS:
            wait_GPUs()
            commands = [[MODEL_PYTHON, "-B", str(packages[RUNTIME] / "run_benchmark.py"),
                "--protocol", str(CONFIG), "--subject", subject, "--admission", str(MODEL_ADMISSION),
                "--admission-sha256", MODEL_ADMISSION_SHA, "--input-manifest", str(manifest),
                "--input-manifest-sha256", sha(manifest), "--adapter-dir", ADAPTER, "--annotation", ANNOTATION,
                "--out", str(out / subject), "--feature-cache", str(out / "features"),
                "--shards", "4", "--shard", str(index), "--device", "cuda:0"] for index in range(4)]
            publication = {"path": out / subject / "run.json", "subject": subject, "ids": ids,
                           "manifest_sha": sha(manifest), "runtime_sha": proof["runtime_manifest_sha256"]}
            run("full3035-raw-inference-" + subject, commands, cwd=packages[RUNTIME], timeout=7 * 24 * 3600,
                gpu=True, publication=publication)
        counts = complete_populations(out, ids, manifest_sha=sha(manifest), runtime_sha=proof["runtime_manifest_sha256"])
        publish("all-three-full-populations-complete-before-scoring", decision_counts=counts)
        score = out / "complete-score.json"
        run("unchanged-complete-official-scorer", [[CPU_PYTHON, "-B", str(packages[RUNTIME] / "score_complete.py"),
            "--protocol", str(CONFIG), "--adapter-dir", ADAPTER, "--annotation", ANNOTATION,
            "--root", str(out), "--out", str(score)]], cwd=packages[RUNTIME], timeout=3600)
        result = {"complete": True, "passed": True, "policy": POLICY, "git_commit": binding["git_commit"],
            "package_manifests_sha256": binding["package_manifests_sha256"], **proof,
            "input_manifest_sha256": sha(manifest), "composition_receipt_sha256": sha(composition_receipt),
            "decision_counts": counts, "score_report_sha256": sha(score), "wall_seconds": time.monotonic() - began,
            "unowned_processes_stopped": 0, "new_training_or_architecture": False,
            "partial_quality_read": False, "official_submission_claimed": False}
        write(out / "export/pipeline-completion.json", result, immutable=True)
        publish("complete", passed=True, decision_counts=counts, receipt_sha256=sha(out / "export/pipeline-completion.json"))
    except BaseException as error:
        (out / "private").mkdir(parents=True, exist_ok=True)
        (out / "private/pipeline-error.txt").write_text(traceback.format_exc())
        code = str(error) if re.fullmatch(r"[A-Za-z0-9_]+", str(error)) else "inspect_owned_pipeline_private_logs"
        publish("held", passed=False, hold_code=code, error_type=type(error).__name__)
        raise


if __name__ == "__main__":
    main()
