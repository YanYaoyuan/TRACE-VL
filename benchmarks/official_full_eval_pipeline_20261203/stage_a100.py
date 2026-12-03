"""Exact-commit source stager and detached finite official evaluation bootstrap."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

REPO = Path("/data/yyy/TRACE-VL")
PACKAGE = "official_full_eval_pipeline_20261203"
PACKAGES = ("official_full_history_runner_20261203", "official_ovo_input_composition_20261203", PACKAGE)
STAGE = Path("/data/yyy/tracevl-official-full-evaluation-20261203-001")
OUT = Path("/data/yyy/tracevl-runs/official-full-evaluation-20261203-001")


def need(value, code):
    if not value:
        raise ValueError(code)


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def git_bytes(commit, path):
    return subprocess.check_output(["git", "-C", str(REPO), "show", commit + ":" + str(path)], timeout=60)


def immutable(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        need(path.read_bytes() == raw, "existing_staged_bytes_differ")
    else:
        with path.open("xb") as stream:
            stream.write(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--stage", type=Path, default=STAGE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    os.umask(0o077)
    need(re.fullmatch(r"[0-9a-f]{40}", args.commit), "exact_full_Git_commit_required")
    stage, out = args.stage.resolve(), args.out.resolve()
    need(stage.parent == Path("/data/yyy") and stage.name.startswith("tracevl-official-full-evaluation-")
         and out.parent == Path("/data/yyy/tracevl-runs") and out.name.startswith("official-full-evaluation-"),
         "dedicated_A100_stage_and_output_required")
    present = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", args.commit + "^{commit}"],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
    if present.returncode:
        subprocess.run(["git", "-C", str(REPO), "fetch", "origin", args.commit], check=True, timeout=180,
                       stdin=subprocess.DEVNULL)
    need(subprocess.check_output(["git", "-C", str(REPO), "rev-parse", args.commit + "^{commit}"],
                                 text=True, timeout=30).strip() == args.commit, "exact_commit_object_required")
    own = Path("benchmarks") / PACKAGE / "stage_a100.py"
    need(Path(__file__).read_bytes() == git_bytes(args.commit, own), "bootstrap_bytes_differ_from_exact_commit")
    stage.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    with (stage / ".stage.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        hashes = {}
        for package in PACKAGES:
            prefix = Path("benchmarks") / package
            raw = git_bytes(args.commit, prefix / "source-manifest.json")
            manifest = json.loads(raw)
            need(manifest.get("source_only") is True and manifest.get("files"), "complete_source_only_package_required")
            hashes[package] = sha_bytes(raw)
            immutable(stage / prefix / "source-manifest.json", raw)
            for name, expected in manifest["files"].items():
                need(Path(name).name == name and name not in ("", ".", ".."), "safe_package_member_required")
                member = git_bytes(args.commit, prefix / name)
                need(sha_bytes(member) == expected, "exact_commit_package_hash_differs")
                immutable(stage / prefix / name, member)
        path = stage / "benchmarks" / PACKAGE / "pipeline.py"
        spec = importlib.util.spec_from_file_location("official_finite_full_eval_pipeline", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        binding = {"policy": module.POLICY, "git_commit": args.commit, "stage": str(stage), "out": str(out),
                   "package_manifests_sha256": hashes,
                   "model_evidence": module.validate_model_evidence(stage / "benchmarks" / module.RUNTIME),
                   "CPU_binding_sha256": module.cpu_binding_identity(),
                   "original_GPU_processes_must_be_preserved": True}
        module.write(stage / "stage-binding.json", binding, immutable=True)
        launched = out / "private/launched.json"
        if launched.exists():
            print("EXISTING_FINITE_PIPELINE_LAUNCH=" + launched.read_text(), flush=True)
            return
        need(not (out / "private/starting.json").exists(), "inspect_previous_partial_pipeline_launch_before_retry")
        checks = out / "A100-CPU-contracts.json"
        if not checks.exists():
            result = {"passed": True, "A100_only": True, "binding_sha256": module.sha(stage / "stage-binding.json")}
            for package, test, key, minimum in ((PACKAGE, "test_pipeline", "pipeline_tests", 6),
                    (module.COMPOSER, "test_compose", "composer_tests", 7)):
                log = out / "private" / (key + ".log")
                log.parent.mkdir(parents=True, exist_ok=True)
                with log.open("xb") as stream:
                    check = subprocess.run([module.CPU_PYTHON, "-B", "-m", "unittest", "-q", test],
                        cwd=stage / "benchmarks" / package, env=module.clean_env(), stdin=subprocess.DEVNULL,
                        stdout=stream, stderr=subprocess.STDOUT, timeout=600)
                need(check.returncode == 0, "A100_stdlib_contracts_failed_see_private_log")
                result[key] = module.validate_CPU_log(log.read_text(), minimum)
                result[key + "_log_sha256"] = module.sha(log)
            module.write(checks, result, immutable=True)
        else:
            checked = module.read(checks)
            need(checked.get("passed") is True and checked.get("binding_sha256") == module.sha(stage / "stage-binding.json")
                 and checked.get("pipeline_tests", 0) >= 6 and checked.get("composer_tests", 0) >= 7,
                 "existing_A100_contracts_binding_changed")
        module.write(out / "private/starting.json", {"git_commit": args.commit, "started_unix": time.time()}, immutable=True)
        command = [module.CPU_PYTHON, "-B", str(path), "--stage-root", str(stage), "--out", str(out)]
        log = out / "private/pipeline.log"
        with log.open("ab", buffering=0) as stream:
            child = subprocess.Popen(command, cwd=path.parent, env=module.clean_env(), stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        receipt = {"git_commit": args.commit, "package_manifests_sha256": hashes, "pid": child.pid,
                   "started_unix": time.time(), "command": command, "stage": str(stage), "out": str(out),
                   "status": "finite_worker_started_dependencies_and_all_GPU_idle_still_required",
                   "existing_GPU_jobs_stopped": 0, "new_training_started": False}
        module.write(launched, receipt, immutable=True)
        print("OFFICIAL_FULL_EVALUATION_PIPELINE_STARTED=" + json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        code = str(error) if re.fullmatch(r"[A-Za-z0-9_]+", str(error)) else "inspect_owned_pipeline_staging_logs"
        print(json.dumps({"launched": False, "hold_code": code, "error_type": type(error).__name__}), flush=True)
        sys.exit(1)
