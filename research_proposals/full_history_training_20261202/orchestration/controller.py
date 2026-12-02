"""Bounded paired full/grid continuation; launched explicitly by the A100 operator.

No model is constructed by import. Only owned process groups are stopped, and
all six complete development populations precede the quality finalizer.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import traceback

ARMS = ("full", "grid")
DATASETS = ("nextqa", "ovo")
EVAL_CONFIGS = (("full", "full"), ("grid", "full"), ("grid", "grid"))
BASE_ENV = {
    "USE_HUB_KERNELS": "NO", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
    "TRACE_WANDB": "0", "TRACE_SWANLAB": "0", "WANDB_MODE": "offline",
    "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
}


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
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def verify_package(package):
    package = Path(package)
    manifest = read(package / "bundle-manifest.json")
    need(manifest.get("source_only") is True and manifest.get("files"), "bound_source_bundle_required")
    for name, expected in manifest["files"].items():
        relative = Path(name)
        need(not relative.is_absolute() and ".." not in relative.parts and sha(package / relative) == expected,
             "package_source_bytes_differ")
    return sha(package / "bundle-manifest.json")


def verify_assets(protocol):
    training = protocol["training"]
    for path_key, hash_key in (("manifest", "manifest_sha256"), ("media_index", "media_index_sha256")):
        need(sha(training[path_key]) == training[hash_key], "fixed_TRAIN_asset_changed")
    for item in protocol["evaluation"]["datasets"].values():
        for path_key, hash_key in (("manifest", "manifest_sha256"), ("media_index", "media_index_sha256")):
            need(sha(item[path_key]) == item[hash_key], "fixed_development_asset_changed")
        if "binding" in item:
            need(sha(item["binding"]) == item["binding_sha256"], "fixed_development_binding_changed")
    release_path = Path(protocol["source_root"]) / "full-history-release.json"
    release = read(release_path)
    need(sha(release_path) == protocol["model_release_sha256"]
         and release.get("id") == digest({key: value for key, value in release.items() if key != "id"})
         and release.get("common_parent") == protocol["common_parent"], "new_model_release_or_parent_changed")
    need(sha(Path(protocol["parent_checkpoint"]) / "complete.json")
         == protocol["common_parent"]["complete_sha256"], "actual_latest_F_parent_changed")
    return release


def train_command(protocol, root, arm, *, engineering=False):
    need(arm in ARMS, "unknown_training_arm")
    root = Path(root)
    need(not engineering or "engineering" in str(root), "separate_engineering_root_required")
    item = protocol["training"]
    args = [protocol["python"], "-B", "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
            "--nproc-per-node=4", "--module", "trace_vl.core_vlm.train",
            "--full-history-arm", arm, "--model", protocol["model"],
            "--manifest", item["manifest"], "--training-media-index", item["media_index"],
            "--init-checkpoint", protocol["parent_checkpoint"], "--out", str(root / "train" / arm),
            "--feature-cache", str(root / "train-features"),
            "--native-observation-policy", item["observation_policy"], "--native-prefix", "all",
            "--mode", "full" if arm == "full" else "grid", "--pool-grid", "4", "4",
            "--recent-dense-steps", "0" if arm == "full" else "2", "--temporal", "none",
            "--native-calibration", "none", "--side-attention", "none",
            "--rank", str(item["lora_rank"]), "--steps", str(item["steps"]),
            "--pixels", str(item["pixels"]), "--timestamp-policy", item["timestamp_policy"],
            "--native-backend", "torch", "--native-check", "--updates", str(item["updates"]),
            "--accumulation", str(item["accumulation"]), "--microbatch-size", str(item["microbatch_size"]),
            "--seed", str(item["seed"]), "--lr", str(item["lr"]), "--save-every", str(item["save_every"]),
            "--decode-workers", "4", "--prefetch-accumulation", "--cache-mb", "512"]
    if engineering:
        args += ["--stop-after", "2"]
    return args, {**os.environ, **BASE_ENV, "CUDA_VISIBLE_DEVICES": "0,1,2,3",
                  "PYTHONPATH": str(Path(protocol["source_root"]) / "src")}


def eval_command(package, protocol_path, protocol, root, dataset, arm, read_mode, shard):
    need(dataset in DATASETS and (arm, read_mode) in EVAL_CONFIGS and shard in range(4),
         "unknown_evaluation_population")
    args = [protocol["python"], "-B", str(Path(package) / "evaluation/evaluate.py"),
            "--protocol", str(protocol_path), "--arm", arm, "--read-mode", read_mode, "--dataset", dataset,
            "--checkpoint", str(Path(root) / "train" / arm / "checkpoint-000256"),
            "--out", str(Path(root) / "eval" / dataset / (arm + "_" + read_mode)),
            "--feature-cache", str(Path(root) / "eval-features"),
            "--shards", "4", "--shard", str(shard), "--device", "cuda:0"]
    return args, {**os.environ, **BASE_ENV, "CUDA_VISIBLE_DEVICES": str(shard),
                  "PYTHONPATH": str(Path(protocol["source_root"]) / "src")}


def eval_smoke_command(package, protocol_path, protocol, engineering, arm, read_mode):
    need((arm, read_mode) in EVAL_CONFIGS, "unknown_evaluator_smoke_configuration")
    item = protocol["smoke_data"]
    out = Path(engineering) / "evaluation-TRAIN-smoke" / (arm + "_" + read_mode)
    command = [protocol["python"], "-B", str(Path(package) / "evaluation/evaluate.py"),
        "--protocol", str(protocol_path), "--arm", arm, "--read-mode", read_mode, "--dataset", "nextqa",
        "--checkpoint", protocol["smoke_checkpoints"][arm], "--out", str(out),
        "--feature-cache", str(Path(engineering) / "evaluation-TRAIN-features"),
        "--smoke", "--binding", item["binding"], "--manifest", item["manifest"],
        "--media-index", item["media_index"], "--shards", "1", "--shard", "0", "--device", "cuda:0"]
    return command, {**os.environ, **BASE_ENV, "CUDA_VISIBLE_DEVICES": "0",
                     "PYTHONPATH": str(Path(protocol["source_root"]) / "src")}, out


def validate_audit(value, target, release_id):
    need(value.get("complete") is True and value.get("passed") is True
         and value.get("target_update") == target and value.get("model_release_id") == release_id
         and value.get("same_initial_LoRA") is True and value.get("same_complete_schedule") is True
         and value.get("same_actual_ID_order") is True and value.get("quality_read") is False
         and set(value.get("arms", {})) == set(ARMS)
         and all(item.get("passed") is True and item.get("updates") == target
                 for item in value["arms"].values()), "paired_training_audit_required")


def validate_probe(value, release_id, parent):
    need(value.get("complete") is True and value.get("passed") is True
         and value.get("engineering_only") is True
         and value.get("protocol") == "full-history-two-QA-engineering-v1"
         and value.get("release_id") == release_id and value.get("actual_updates_per_arm") == 2
         and value.get("same_parent") == {key: item for key, item in parent.items() if key != "complete_sha256"}
         and value.get("new_parameters") == 0 and value.get("benchmark_questions_read") == 0
         and value.get("quality_result") is False and set(value.get("arms", {})) == set(ARMS),
         "complete_bound_native_gradient_probe_required")
    for arm in ARMS:
        item = value["arms"][arm]
        need(item.get("passed") is True and item.get("actual_updates") == 2
             and item.get("fresh_optimizer") is True and item.get("native", {}).get("passed") is True
             and item.get("parent_exact", {}).get("exact_checkpoint_copy") is True
             and item["parent_exact"].get("parameter_sha256") == parent["adapter_sha256"]
             and item.get("gradient_checkpointing") == {"enabled": True, "use_reentrant": False}
             and all(item.get("roundtrip", {}).get(key) is True for key in (
                 "parameters_exact", "optimizer_exact", "RNG_exact", "teacher_all_vocab_exact",
                 "targets_EOS_exact", "raw8_first_all_vocab_exact")), "actual_QA_probe_roundtrip_required")
        updates = item.get("updates", [])
        need([entry.get("update") for entry in updates] == [1, 2]
             and all(entry.get("all_gradients_finite") is True
                     and all(type(entry.get(key)) in (int, float) and math.isfinite(entry[key]) and entry[key] > 0
                             for key in ("lora_gradient_norm", "lora_delta_norm")) for entry in updates),
             "two_actual_finite_gradient_and_optimizer_updates_required")
    need(value["arms"]["grid"]["native"].get("exact_standard_F_prefix_and_raw8") is True,
         "grid_probe_must_reproduce_existing_F_prefix_and_raw8")


def gpu_free(protocol):
    rows = list(csv.reader(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free,name", "--format=csv,noheader,nounits"],
        text=True, timeout=20).splitlines()))
    need(len(rows) == 4 and {int(row[0]) for row in rows} == {0, 1, 2, 3}
         and all("A100" in row[2] and int(row[1]) >= protocol["resources"]["minimum_free_MiB_each"] for row in rows),
         "all_four_A100s_must_be_free")
    need(not subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                                    text=True, timeout=20).strip(), "unrelated_GPU_compute_active")


def await_gpu(protocol):
    deadline = time.monotonic() + 60
    while True:
        try:
            gpu_free(protocol)
            return
        except ValueError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(3)


def stop_owned(process):
    if process.poll() is not None:
        return
    try:
        need(os.getpgid(process.pid) == process.pid, "owned_process_group_required")
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=15)
    except ProcessLookupError:
        pass


def run_batch(jobs, budget, logs, cwd):
    children, started = [], time.monotonic()
    logs.mkdir(parents=True, exist_ok=True)
    try:
        for name, command, env in jobs:
            log = (logs / (name + ".private.log")).open("ab", buffering=0)
            child = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            children.append((child, log))
        while True:
            states = [child.poll() for child, _log in children]
            need(all(code is None or code == 0 for code in states), "owned_child_failed_see_private_log")
            if all(code == 0 for code in states):
                return
            if time.monotonic() - started >= budget:
                raise TimeoutError("bounded_owned_job_timeout")
            time.sleep(2)
    finally:
        for child, log in children:
            stop_owned(child)
            log.close()


def checkpoint_exists(root, arm, target):
    folder = Path(root) / "train" / arm
    path = folder / f"checkpoint-{target:06d}/complete.json"
    if not path.is_file():
        return False
    record, run = read(path), read(folder / "run.json")
    need(record.get("run") == run.get("id") and record.get("update") == target and record.get("files"),
         "existing_checkpoint_binding_differs")
    for name, expected in record["files"].items():
        relative = Path(name)
        need(not relative.is_absolute() and ".." not in relative.parts and sha(path.parent / relative) == expected,
             "existing_checkpoint_bytes_differ")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("protocol.json"))
    args = parser.parse_args()
    os.umask(0o077)
    package = Path(__file__).resolve().parents[1]
    protocol = read(args.protocol)
    root, engineering = Path(protocol["training_root"]), Path(protocol["engineering_root"])
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".controller.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    bundle_sha = verify_package(package)
    release = verify_assets(protocol)
    binding = {"protocol_sha256": sha(args.protocol), "bundle_sha256": bundle_sha,
               "model_release_id": release["id"], "quality_root": str(root), "engineering_root": str(engineering)}
    if (root / "controller-binding.json").exists():
        need(read(root / "controller-binding.json") == binding, "controller_binding_changed")
    else:
        write(root / "controller-binding.json", binding)
    need(shutil.disk_usage(root).free >= protocol["resources"]["minimum_start_disk_GiB"] * (1 << 30),
         "insufficient_start_disk")
    logs = root / "private/logs"
    def status(phase, **extra):
        write(root / "controller-status.json", {"phase": phase, "updated_unix": time.time(),
              "partial_quality_read": False, "automatic_training_expansion": False, **extra})
    cpu_env = {**os.environ, **BASE_ENV, "CUDA_VISIBLE_DEVICES": "",
               "PYTHONPATH": str(Path(protocol["source_root"]) / "src")}
    def stop_controller(_signal, _frame):
        raise KeyboardInterrupt("owned_controller_stop_requested")
    signal.signal(signal.SIGTERM, stop_controller)
    audit_script = package / "orchestration/audit_training.py"
    def audit(where, target):
        receipt = Path(where) / f"training-audit-{target:06d}.json"
        run_batch([(f"audit-{target}-{Path(where).name}",
            [protocol["python"], "-B", str(audit_script), "--protocol", str(args.protocol),
             "--root", str(where), "--target", str(target), "--out", str(receipt)], cpu_env)],
            protocol["timeouts"]["CPU_audit_seconds"], logs, package)
        validate_audit(read(receipt), target, release["id"])
    try:
        status("TRAIN-native-gradient-admission")
        probe_root = engineering / "single-GPU-probe"
        probe_receipt = probe_root / "receipt.json"
        if not probe_receipt.is_file():
            await_gpu(protocol)
            run_batch([("single-GPU-probe", [protocol["python"], "-B", "-m",
                "trace_vl.core_vlm.full_history_probe", "--out", str(probe_root)],
                {**cpu_env, "CUDA_VISIBLE_DEVICES": "0"})], protocol["timeouts"]["probe_seconds"], logs, package)
        validate_probe(read(probe_receipt), release["id"], protocol["common_parent"])
        for arm in ARMS:
            status("four-rank-engineering", arm=arm, target_updates=256, stop_after=2)
            if not checkpoint_exists(engineering, arm, 2):
                await_gpu(protocol)
                command, env = train_command(protocol, engineering, arm, engineering=True)
                run_batch([("engineering-" + arm, command, env)], protocol["timeouts"]["engineering_arm_seconds"], logs, package)
        audit(engineering, 2)
        for arm, read_mode in EVAL_CONFIGS:
            status("evaluator-TRAIN-admission", arm=arm, read_mode=read_mode)
            command, env, smoke_out = eval_smoke_command(package, args.protocol, protocol, engineering, arm, read_mode)
            if not (smoke_out / "smoke-ok.json").is_file():
                await_gpu(protocol)
                run_batch([("evaluator-TRAIN-" + arm + "_" + read_mode, command, env)],
                          protocol["timeouts"]["probe_seconds"], logs, package)
            smoke = read(smoke_out / "smoke-ok.json")
            need(smoke.get("complete") is True and smoke.get("passed") is True
                 and smoke.get("engineering_only") is True, "evaluator_TRAIN_admission_required")
        for arm in ARMS:
            status("training", arm=arm, target_updates=256)
            if not checkpoint_exists(root, arm, 256):
                await_gpu(protocol)
                command, env = train_command(protocol, root, arm)
                run_batch([("train-" + arm, command, env)], protocol["timeouts"]["training_arm_seconds"], logs, package)
        audit(root, 256)
        for dataset in DATASETS:
            for arm, read_mode in EVAL_CONFIGS:
                status("evaluating-complete-population", dataset=dataset, arm=arm, read_mode=read_mode)
                await_gpu(protocol)
                jobs = [(f"eval-{dataset}-{arm}-{read_mode}-{shard}", *eval_command(
                    package, args.protocol, protocol, root, dataset, arm, read_mode, shard)) for shard in range(4)]
                run_batch(jobs, protocol["timeouts"]["evaluation_population_seconds"], logs, package)
        status("all-six-workers-finished-validating-populations")
        run_batch([("finalize", [protocol["python"], "-B", str(package / "evaluation/finalize.py"),
            "--protocol", str(args.protocol), "--root", str(root), "--out", str(root / "final-report.json")], cpu_env)],
            protocol["timeouts"]["CPU_audit_seconds"], logs, package)
        need(read(root / "final-report.json").get("complete") is True, "complete_final_report_required")
        status("complete", all_six_complete=True, final_report_sha256=sha(root / "final-report.json"))
    except BaseException as error:
        logs.mkdir(parents=True, exist_ok=True)
        (logs / "controller-error.private.txt").write_text(traceback.format_exc())
        status("held", error_type=type(error).__name__)
        raise


if __name__ == "__main__":
    main()
