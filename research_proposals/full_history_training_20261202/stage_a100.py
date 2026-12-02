"""A100-only exact-commit installer, CPU admission and detached paired controller."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

PREFIX = "research_proposals/full_history_training_20261202/"


def need(value, code):
    if not value:
        raise ValueError(code)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--repo", type=Path, default=Path("/data/yyy/TRACE-VL"))
    parser.add_argument("--stage", type=Path, default=Path("/data/yyy/tracevl-full-history-training-20261202-001"))
    parser.add_argument("--CPU-only", action="store_true", help="Stage and run CPU contracts; do not launch a controller")
    args = parser.parse_args()
    need(re.fullmatch(r"[0-9a-f]{40}", args.commit), "exact_commit_SHA_required")
    os.umask(0o077)
    def blob(name):
        relative = Path(name)
        need(not relative.is_absolute() and ".." not in relative.parts, "unsafe_bundle_path")
        return subprocess.check_output(["git", "show", args.commit + ":" + PREFIX + name], cwd=args.repo, timeout=60)
    raw = blob("bundle-manifest.json")
    manifest = json.loads(raw)
    need(manifest.get("source_only") is True and manifest.get("files"), "complete_source_manifest_required")
    binding = {"source_commit": args.commit, "bundle_manifest_sha256": hashlib.sha256(raw).hexdigest(),
               "stage": str(args.stage.resolve())}
    args.stage.mkdir(parents=True, exist_ok=True)
    stage_binding = args.stage / "stage-binding.json"
    if stage_binding.exists():
        need(json.loads(stage_binding.read_bytes()) == binding, "existing_stage_identity_differs")
    else:
        need(not any(args.stage.iterdir()), "fresh_or_matching_stage_required")
        write(stage_binding, binding)
    for name, expected in manifest["files"].items():
        data = blob(name)
        need(hashlib.sha256(data).hexdigest() == expected, "git_source_hash_differs")
        destination = args.stage / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            need(destination.read_bytes() == data, "existing_stage_source_bytes_differ")
        else:
            with destination.open("xb") as stream:
                stream.write(data)
    destination = args.stage / "bundle-manifest.json"
    if destination.exists():
        need(destination.read_bytes() == raw, "existing_bundle_manifest_differs")
    else:
        with destination.open("xb") as stream:
            stream.write(raw)
    protocol_path = args.stage / "orchestration/protocol.json"
    protocol = json.loads(protocol_path.read_bytes())
    need(Path(protocol["stage"]).resolve() == args.stage.resolve()
         and Path(protocol["source_root"]).resolve() == (args.stage / "model").resolve(), "bound_stage_paths_differ")
    root = Path(protocol["training_root"])
    root.mkdir(parents=True, exist_ok=True)
    private = root / "private"
    private.mkdir(exist_ok=True)
    python = protocol["python"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
           "PYTHONPATH": str(args.stage / "model/src"), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
           "TRACE_WANDB": "0", "TRACE_SWANLAB": "0", "WANDB_MODE": "offline"}
    commands = [
        ("model-CPU-contracts", [python, "-B", "-m", "unittest", "discover", "-s", str(args.stage / "model/tests"),
                                 "-p", "test_full_history*.py", "-v"]),
        ("evaluation-CPU-contracts", [python, "-B", "-m", "unittest", "discover", "-s", str(args.stage / "evaluation"),
                                      "-p", "test_contract.py", "-v"]),
        ("orchestration-CPU-contracts", [python, "-B", "-m", "unittest", "discover", "-s", str(args.stage / "orchestration"),
                                         "-p", "test_controller.py", "-v"]),
        ("static-F-E9", [python, "-B", "-m", "ruff", "check", "--select", "F,E9", str(args.stage / "orchestration"),
                          str(args.stage / "evaluation"), str(args.stage / "stage_a100.py"),
                          str(args.stage / "model/src/trace_vl/core_vlm/full_history_training.py"),
                          str(args.stage / "model/src/trace_vl/core_vlm/full_history_probe.py"),
                          str(args.stage / "model/src/trace_vl/core_vlm/train.py")]),
    ]
    checks = {}
    for name, command in commands:
        log_path = private / (name + ".log")
        started = time.monotonic()
        with log_path.open("wb") as log:
            result = subprocess.run(command, cwd=args.stage, env=env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, timeout=600, check=False)
        checks[name] = {"exit_code": result.returncode, "log_sha256": sha(log_path),
                        "seconds": time.monotonic() - started}
        write(root / "CPU-contracts.json", {**binding, "checks": checks, "passed": all(v["exit_code"] == 0 for v in checks.values()),
                                           "models_or_GPUs_used": False})
        need(result.returncode == 0, name + "_failed_see_private_log")
    if args.CPU_only:
        print(json.dumps({"source_commit": args.commit, "CPU_contracts_passed": True, "GPU_controller_started": False}))
        return
    status_path = root / "controller-status.json"
    if status_path.exists() and json.loads(status_path.read_bytes()).get("phase") == "complete":
        print(json.dumps({"source_commit": args.commit, "already_complete": True, "GPU_controller_started": False}))
        return
    launch_path = root / "controller-launch.json"
    if launch_path.exists():
        previous = json.loads(launch_path.read_bytes())
        pid = previous.get("pid")
        cmdline = Path(f"/proc/{pid}/cmdline") if type(pid) is int else None
        if cmdline is not None and cmdline.is_file() and str(args.stage / "orchestration/controller.py").encode() in cmdline.read_bytes():
            print(json.dumps({"source_commit": args.commit, "existing_controller_running": True, "pid": pid}))
            return
    with (private / "controller.log").open("ab", buffering=0) as log:
        child = subprocess.Popen([python, "-B", str(args.stage / "orchestration/controller.py"),
                                  "--protocol", str(protocol_path)], cwd=args.stage, env=env,
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    launch = {**binding, "protocol_sha256": sha(protocol_path), "CPU_contracts_passed": True,
              "pid": child.pid, "started_unix": time.time(), "controller_detached": True,
              "new_quality_root": str(root), "full_candidate_trains_first": True,
              "six_complete_evaluation_populations_before_quality": True, "partial_quality_read": False}
    write(launch_path, launch)
    print(json.dumps(launch))


if __name__ == "__main__":
    main()
