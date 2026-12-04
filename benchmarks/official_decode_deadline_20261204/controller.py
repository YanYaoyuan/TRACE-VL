"""Exact-commit resource TRAIN admission, then unchanged old-pipeline continuation."""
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
import threading
import time
import traceback

PACKAGE = "official_decode_deadline_20261204"
REPO = Path("/data/yyy/TRACE-VL")
STAGE = Path("/data/yyy/tracevl-official-decode-deadline-20261204-001")
OUT = Path("/data/yyy/tracevl-runs/official-decode-deadline-20261204-001")
CPU_PYTHON = "/usr/bin/python3"


def need(value, code):
    if not value:
        raise ValueError(code)


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path, value, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if immutable:
        if path.exists():
            need(path.read_text() == raw, "immutable_resource_evidence_changed")
        else:
            with path.open("x") as stream:
                stream.write(raw)
    else:
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(raw)
        temporary.replace(path)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def worker(args, package):
    resource = load_module("resource_deadline_verified_adapter", package / "deadline_adapter.py")
    own_sha = resource.authenticate()
    binding = resource.read(args.stage / "stage-binding.json")
    need(binding.get("resource_manifest_sha256") == own_sha and binding.get("stage") == str(args.stage)
         and binding.get("out") == str(args.out), "exact_resource_stage_binding_required")
    checks = resource.read(args.out / "CPU-contracts.json")
    need(checks.get("passed") is True and checks.get("tests_run") == 4
         and checks.get("binding_sha256") == resource.sha(args.stage / "stage-binding.json"), "actual_bound_A100_four_contracts_required")
    lock = (args.out / ".worker.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    old = load_module("resource_deadline_unchanged_old_pipeline", resource.PIPELINE / "pipeline.py")
    old.validate_model_evidence(resource.RUNTIME)
    executable = package / "model_python.py"
    need(os.access(executable, os.X_OK), "resource_model_wrapper_executable_required")
    stopped = threading.Event()
    signal.signal(signal.SIGTERM, lambda _s, _f: stopped.set())
    signal.signal(signal.SIGINT, lambda _s, _f: stopped.set())
    def status(phase, **extra):
        write(args.out / "status.json", {"phase": phase, "policy": resource.POLICY, "updated_unix": time.time(),
              "pid": os.getpid(), "partial_quality_read": False, "unowned_processes_stopped": 0, **extra})
    baseline_path = args.out / "private/original-raw-response-hashes.json"
    baseline = None
    try:
        # Reserve the old queue while establishing a fresh resource admission.
        # Release before old.main() acquires this same unchanged pipeline lock.
        with (resource.OLD_OUT / ".pipeline.lock").open("a") as old_lock:
            fcntl.flock(old_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            need(resource.read(resource.OLD_OUT / "private/active-children.json").get("children") == [],
                 "old_pipeline_owned_children_must_already_be_gone")
            if baseline_path.exists():
                baseline = resource.read(baseline_path)
            else:
                baseline = resource.response_snapshot()
                need({key: len(value) for key, value in baseline.items()} == {
                    "full_full": 86, "grid_full": 0, "original4b_full": 0}, "actual_existing86_response_population_required")
                write(baseline_path, baseline, immutable=True)
            resource.validate_snapshot(baseline)
            admission_out = args.out / "resource-admission"
            admission_path = admission_out / "admission-receipt.json"
            if not admission_path.exists():
                deadline = time.monotonic() + 7 * 24 * 3600
                while True:
                    need(not stopped.is_set(), "owned_resource_controller_stop_requested")
                    devices = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free,name", "--format=csv,noheader,nounits"],
                                                       text=True, timeout=20)
                    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                                                    text=True, timeout=20)
                    snapshot = old.gpu_snapshot(devices, apps)
                    status("waiting-for-four-idle-GPUs-before-resource-TRAIN-admission", **snapshot)
                    if snapshot["all_four_idle"]:
                        break
                    need(time.monotonic() < deadline, "bounded_resource_GPU_wait_exhausted")
                    stopped.wait(30)
                command = [str(executable), "-B", str(resource.RUNTIME / "admit.py"), "--protocol", str(old.CONFIG),
                    "--descriptor", str(old.ADMISSION_ROOT / "TRAIN-input/descriptor.json"),
                    "--constants", str(Path(old.ADAPTER) / "upstream/constant.py"), "--out", str(admission_out)]
                child, pgid = None, None
                log = args.out / "private/resource-TRAIN-admission.log"
                try:
                    with log.open("xb") as stream:
                        child = subprocess.Popen(command, cwd=resource.RUNTIME, env=old.clean_env(0), stdin=subprocess.DEVNULL,
                            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                        pgid = child.pid
                        write(args.out / "private/active-child.json", {"pid": child.pid, "pgid": pgid, "command": command})
                        began = time.monotonic()
                        status("resource-TRAIN-admission-running", child_pid=child.pid)
                        while child.poll() is None:
                            need(not stopped.is_set(), "owned_resource_controller_stop_requested")
                            need(time.monotonic() - began < 7200, "bounded_resource_TRAIN_admission_timeout")
                            stopped.wait(1)
                        need(child.returncode == 0, "resource_TRAIN_admission_failed_see_private_log")
                finally:
                    if child is not None:
                        old.stop_owned(child, pgid)
                        write(args.out / "private/active-child.json", {"active": False, "pid": child.pid, "exit_code": child.returncode})
            admission = resource.read(admission_path)
            resource.validate_resource_admission(admission)
            need(admission.get("protocol_sha256") == old.CONFIG_SHA, "same_original_protocol_for_resource_admission_required")
            for subject in resource.SUBJECTS:
                path = admission_out / "private" / (subject + "-runtime-proof.json")
                need(resource.sha(path) == admission["subjects"][subject]["runtime_proof_sha256"], "resource_runtime_proof_bytes_changed")
                proof = resource.read(path)["decode_resource_provenance"]
                need(proof.get("policy") == resource.POLICY and proof.get("resource_manifest_sha256") == own_sha
                     and proof.get("timeout_seconds") == 1800 and proof.get("normalized_sample_AST_exact") is True
                     and proof.get("model_data_function_or_source_modified") is False, "actual_resource_runtime_proof_required")
            resource.validate_snapshot(baseline)
            continuation = {"policy": resource.POLICY, "resource_git_commit": binding["git_commit"],
                "resource_manifest_sha256": own_sha, "resource_admission_sha256": resource.sha(admission_path),
                "executable_wrapper": str(executable), "executable_wrapper_sha256": resource.sha(executable),
                "original_pipeline_manifest_sha256": resource.PIPELINE_MANIFEST,
                "original_runtime_manifest_sha256": resource.RUNTIME_MANIFEST,
                "original_input_manifest_sha256": resource.INPUT_MANIFEST_SHA,
                "original_stage": str(resource.OLD_STAGE), "same_output": str(resource.OLD_OUT),
                "old_raw_hash_baseline_sha256": resource.sha(baseline_path),
                "preserved_initial_raw_response_counts": {key: len(value) for key, value in baseline.items()},
                "original_model_admission_unchanged_sha256": resource.MODEL_ADMISSION_SHA,
                "model_run_cache_and_input_identities_unchanged": True, "changed_resource_only": "decode timeout180 to1800 seconds",
                "partial_quality_read": False, "new_training": False}
            write(args.out / "resource-continuation.json", continuation, immutable=True)
            write(resource.OLD_OUT / "resource-continuations/decode-deadline-20261204-001.json", continuation, immutable=True)
        need(not stopped.is_set(), "owned_resource_controller_stop_requested")
        status("resource-admitted-resuming-unchanged-original-pipeline", resource_admission_sha256=resource.sha(admission_path))
        old.MODEL_PYTHON = str(executable)
        sys.argv = [str(resource.PIPELINE / "pipeline.py"), "--stage-root", str(resource.OLD_STAGE), "--out", str(resource.OLD_OUT)]
        old.main()
        resource.validate_snapshot(baseline)
        status("complete", passed=True, original86_hashes_preserved=True,
               old_completion_sha256=resource.sha(resource.OLD_OUT / "export/pipeline-completion.json"))
    except BaseException as error:
        if baseline is not None:
            resource.validate_snapshot(baseline)
        (args.out / "private/resource-error.txt").write_text(traceback.format_exc())
        code = str(error) if re.fullmatch(r"[A-Za-z0-9_]+", str(error)) else "inspect_owned_resource_private_logs"
        status("held", passed=False, hold_code=code, error_type=type(error).__name__)
        raise


def stage(args):
    need(re.fullmatch(r"[0-9a-f]{40}", args.commit or ""), "exact_full_Git_commit_required")
    def git(path):
        return subprocess.check_output(["git", "-C", str(REPO), "show", args.commit + ":" + str(path)], timeout=60)
    present = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", args.commit + "^{commit}"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
    if present.returncode:
        subprocess.run(["git", "-C", str(REPO), "fetch", "origin", args.commit], check=True, timeout=180)
    prefix = Path("benchmarks") / PACKAGE
    need(Path(__file__).read_bytes() == git(prefix / "controller.py"), "exact_committed_bootstrap_bytes_required")
    args.stage.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.stage / ".stage.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        raw = git(prefix / "source-manifest.json")
        manifest = json.loads(raw)
        need(manifest.get("source_only") is True and manifest.get("files"), "complete_source_only_resource_package_required")
        package = args.stage / prefix
        def immutable(path, content):
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                need(path.read_bytes() == content, "staged_resource_bytes_changed")
            else:
                with path.open("xb") as stream:
                    stream.write(content)
        immutable(package / "source-manifest.json", raw)
        for name, expected in manifest["files"].items():
            need(Path(name).name == name, "safe_resource_package_member_required")
            content = git(prefix / name)
            need(sha_bytes(content) == expected, "exact_resource_source_hash_differs")
            immutable(package / name, content)
        (package / "model_python.py").chmod(0o700)
        resource = load_module("resource_deadline_stage_adapter", package / "deadline_adapter.py")
        own_sha = resource.authenticate()
        binding = {"git_commit": args.commit, "resource_manifest_sha256": own_sha, "stage": str(args.stage),
                   "out": str(args.out), "original_stage_binding_sha256": resource.OLD_BINDING_SHA,
                   "old_pipeline_or_runtime_source_edited": False}
        write(args.stage / "stage-binding.json", binding, immutable=True)
        if (args.out / "launched.json").exists():
            print("EXISTING_RESOURCE_CONTROLLER=" + (args.out / "launched.json").read_text(), flush=True)
            return
        need(not (args.out / "starting.json").exists(), "inspect_previous_partial_resource_launch_before_retry")
        env = {key: value for key, value in os.environ.items() if key not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
        env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
        checks = args.out / "CPU-contracts.json"
        if not checks.exists():
            log = args.out / "CPU-contracts.log"
            with log.open("xb") as stream:
                done = subprocess.run([CPU_PYTHON, "-B", "-m", "unittest", "-q", "test_resource"], cwd=package,
                    env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, timeout=300)
            text = log.read_text()
            counts = re.findall(r"\bRan (\d+) tests? in\b", text)
            need(done.returncode == 0 and counts == ["4"] and re.search(r"(?m)^OK\s*$", text), "actual_A100_four_resource_contracts_required")
            write(checks, {"passed": True, "tests_run": 4, "A100_only": True,
                  "binding_sha256": resource.sha(args.stage / "stage-binding.json"), "log_sha256": resource.sha(log)}, immutable=True)
        write(args.out / "starting.json", {"git_commit": args.commit, "unix": time.time()}, immutable=True)
        command = [CPU_PYTHON, "-B", str(package / "controller.py"), "--worker", "--stage", str(args.stage), "--out", str(args.out)]
        with (args.out / "controller.log").open("ab", buffering=0) as stream:
            child = subprocess.Popen(command, cwd=package, env=env, stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        receipt = {**binding, "pid": child.pid, "started_unix": time.time(), "command": command,
                   "status": "resource_TRAIN_admission_then_original_pipeline_resume_not_yet_admitted"}
        write(args.out / "launched.json", receipt, immutable=True)
        print("DECODE_RESOURCE_CONTINUATION_STARTED=" + json.dumps(receipt, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit")
    parser.add_argument("--stage", type=Path, default=STAGE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    args.stage, args.out = args.stage.resolve(), args.out.resolve()
    need(args.stage.parent == Path("/data/yyy") and args.stage.name.startswith("tracevl-official-decode-deadline-")
         and args.out.parent == Path("/data/yyy/tracevl-runs") and args.out.name.startswith("official-decode-deadline-"),
         "dedicated_resource_stage_and_output_required")
    if args.worker:
        worker(args, args.stage / "benchmarks" / PACKAGE)
    else:
        stage(args)


if __name__ == "__main__":
    main()
