"""Scalar-only monitoring of the new restricted-history training protocol.

Backfill and follow only independent new-run charts. Training files, weights,
raw QA and environment/probe output are never uploaded or modified.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ARMS = ("capacity", "protected")
SCALARS = frozenset("""
update loss answer_tokens visual_tokens dropped_historical_visual_FA_tokens
lr gate_lr gradient_norm accumulation
lora_gradient_norm_after_clip protected_state_gradient_norm_after_clip
lora_parameter_update_l2 protected_state_parameter_update_l2
new_rank_gradient_norm_after_clip mlp_gradient_norm_after_clip
new_rank_parameter_update_l2 mlp_parameter_update_l2
effective_batch_size microbatch_size seconds_per_update
sample_preparation_seconds_rank0 wall_seconds_this_invocation
vision_cache_hits_rank0 vision_cache_writes_rank0 vision_cache_legacy_hits_rank0
vision_cache_skipped_writes_rank0 vision_cache_evicted_files_rank0
vision_cache_evicted_bytes_rank0 vision_cache_bytes_last_publication_rank0
peak_allocated_gib_max peak_reserved_gib_max
""".split())
RANK_SCALARS = frozenset(("hits", "writes", "legacy_hits", "skipped_writes", "evicted_files", "evicted_bytes"))
CONFIG = frozenset("""
updates qualified_TRAIN_examples general_QA temporal_QA global_batch accumulation
microbatch_size seed lr gate_lr save_every memory_cap_gib feature_cache_max_gib
feature_cache_reserve_gib rank alpha lora_rank lora_alpha steps pixels recent_dense_steps
""".split())
SCIENCE = frozenset("""
update loss answer_tokens visual_tokens dropped_historical_visual_FA_tokens
lr gate_lr gradient_norm accumulation
lora_gradient_norm_after_clip protected_state_gradient_norm_after_clip
lora_parameter_update_l2 protected_state_parameter_update_l2
new_rank_gradient_norm_after_clip mlp_gradient_norm_after_clip
new_rank_parameter_update_l2 mlp_parameter_update_l2 effective_batch_size microbatch_size
""".split())
FLAGS = frozenset(("cached_QA_training", "gradient_checkpointing",
                   "functional_native_GDN_cache_updates", "fresh_QA_cache_per_question"))
PROBES = ("hardware", "runtime", "requirements", "conda", "git", "swanlab", "monitor")
STOP = False


def gpu_snapshot():
    try:
        output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total,power.draw",
            "--format=csv,noheader,nounits"], text=True, timeout=10)
        result = {}
        names = ("utilization_percent", "memory_used_mib", "memory_total_mib", "power_watts")
        for line in output.splitlines():
            fields = [value.strip() for value in line.split(",")]
            if len(fields) != 5 or not fields[0].isdigit() or int(fields[0]) not in range(4):
                continue
            for name, value in zip(names, fields[1:]):
                try:
                    number = float(value)
                except ValueError:
                    continue
                if math.isfinite(number):
                    result[f"gpu/{fields[0]}/{name}"] = number
        if result:
            result["gpu/observation_unix"] = time.time()
        return result
    except Exception:
        print(json.dumps({"warning": "numeric_GPU_snapshot_unavailable"}), flush=True)
        return {}


def need(value, code):
    if not value:
        raise ValueError(code)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    raw = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with temporary.open("w") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def sanitized(row):
    result = {"train/" + key: row[key] for key in SCALARS if key in row and numeric(row[key])}
    result.update({"train/" + key: int(row[key]) for key in FLAGS
                   if key in row and type(row[key]) is bool})
    ranks = row.get("vision_cache_session_counts_by_rank", [])
    if isinstance(ranks, list) and len(ranks) <= 4:
        for rank, values in enumerate(ranks):
            if isinstance(values, dict):
                result.update({f"cache/rank{rank}/" + key: values[key]
                               for key in RANK_SCALARS if key in values and numeric(values[key])})
    return result


def metric_rows(path, target):
    if not path.is_file():
        return []
    result = []
    with path.open("rb") as stream:
        while True:
            line = stream.readline(1 << 20)
            if not line:
                break
            need(len(line) < (1 << 20), "metric_line_too_large")
            if not line.endswith(b"\n"):
                break  # current writer has not completed this JSON line
            row = json.loads(line)
            update = row.get("update")
            need(type(update) is int and update == len(result) + 1 and update <= target,
                 "metric_update_order_or_target_changed")
            need(numeric(row.get("loss")), "metric_loss_missing_or_nonfinite")
            result.append((update, sanitized(row), digest({key: row.get(key) for key in SCIENCE | FLAGS})))
    return result


def privacy_environment():
    os.environ.update({"SWANLAB_MODE": "online", "SWANLAB_DISABLE_GIT": "true",
                       "SWANLAB_TERMINAL_PROXY_TYPE": "none", "SWANLAB_DEBUG": "false", "CUDA_VISIBLE_DEVICES": "",
                       "TOKENIZERS_PARALLELISM": "false"})
    for key in PROBES:
        os.environ["SWANLAB_PROBE_" + key.upper()] = "false"


def sdk_settings(swanlab):
    # These fields are documented for the existing SwanLab 0.10.x SDK. Explicit
    # post-construction verification prevents silently ignored privacy options.
    settings = swanlab.Settings(interactive=False, probe=swanlab.Settings.Probe(**{key: False for key in PROBES}),
                               terminal=swanlab.Settings.Terminal(proxy_type="none"))
    payload = settings.model_dump()
    need(all(payload.get("probe", {}).get(key) is False for key in PROBES)
         and payload.get("terminal", {}).get("proxy_type") == "none",
         "SDK_did_not_accept_scalar_only_privacy_settings")
    return settings


def stop(_signum, _frame):
    global STOP
    STOP = True


def worker(args):
    privacy_environment()
    state_dir = args.state_dir / args.arm
    state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = (state_dir / ".sidecar.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path, status_path = state_dir / "state.json", state_dir / "status.json"
    folder = args.run_root / "train" / args.arm
    session = None
    swanlab = settings = None
    state = None
    enqueued = 0
    pending = {}
    began = last_flush = time.monotonic()
    backfill_boundary = None
    snapshot, gpu_attempt = {}, 0.

    def status(phase, **extra):
        value = {"arm": args.arm, "phase": phase, "unix": time.time(),
                 "scalar_only": True, "training_processes_changed": 0, **extra}
        write(status_path, value)
        print(json.dumps(value), flush=True)

    def flush():
        nonlocal session, pending, last_flush
        if session is None:
            return
        session.finish()  # SDK drains its persisted scalar queue before commit
        session = None
        state["science_sha256_by_step"].update(pending)
        state["sdk_finished_through_update"] = enqueued
        state["last_finish_unix"] = time.time()
        write(state_path, state)
        pending = {}
        last_flush = time.monotonic()
        status("following", sdk_finished_through_update=enqueued, url=state.get("url"))

    try:
        while not STOP:
            if args.max_seconds and time.monotonic() - began >= args.max_seconds:
                break
            if not (folder / "run.json").is_file():
                if args.once:
                    status("waiting-for-arm")
                    return
                time.sleep(args.poll_seconds)
                continue
            run = read(folder / "run.json")
            config = run.get("config", {})
            need(run.get("protected_state_arm") == args.arm
                 and run.get("protocol") == "trace-history-channel-joint-QA-v1"
                 and config.get("updates") == 1024 and config.get("qualified_TRAIN_examples") == 16384
                 and config.get("history_attention_policy") == "drop_old_visual"
                 and config.get("cached_QA_training") is True
                 and config.get("gradient_checkpointing") is False
                 and config.get("functional_native_GDN_cache_updates") is True,
                 "expected_new_history_channel_16K_1024_arm_required")
            public_config = {key: value for key, value in config.items() if key in CONFIG and numeric(value)}
            public_config.update(history_attention_policy="drop_old_visual",
                cached_QA_training=True, gradient_checkpointing=False,
                functional_native_GDN_cache_updates=True, fresh_QA_cache_per_question=True,
                constant_memory_streaming_claim=False)
            initial_path = folder / "initialization.json"
            if initial_path.is_file():
                initial = read(initial_path)
                groups = initial.get("parameter_groups", {})
                for group in ("lora", "protected_state"):
                    count = groups.get(group, {}).get("parameters")
                    if numeric(count):
                        public_config["trainable_" + group + "_parameters"] = count
                if all("trainable_" + group + "_parameters" in public_config for group in ("lora", "protected_state")):
                    public_config["trainable_total_parameters"] = sum(public_config["trainable_" + group + "_parameters"]
                                                                     for group in ("lora", "protected_state"))
            if state is None:
                binding = digest({"training_run": run["id"], "arm": args.arm, "project": args.project,
                                  "workspace": args.workspace, "group": args.group})
                state = read(state_path) if state_path.is_file() else {
                    "schema": "history-channel-scalar-swanlab-sidecar-v1", "binding": binding,
                    "cloud_run_id": digest({"binding": binding})[:21],
                    "sdk_finished_through_update": 0, "science_sha256_by_step": {}}
                need(state.get("binding") == binding, "local_state_bound_to_different_training_or_cloud_target")
                enqueued = state["sdk_finished_through_update"]
            rows = metric_rows(folder / "metrics.jsonl", config["updates"])
            if backfill_boundary is None:
                backfill_boundary = len(rows)
            # Resume may temporarily truncate metrics back to the last checkpoint.
            # Wait for rewritten rows and reject changed scientific results at a
            # previously published step; wall/cache timing may legitimately differ.
            for update, _values, scientific in rows:
                known = state["science_sha256_by_step"].get(str(update)) or pending.get(str(update))
                need(known is None or known == scientific, "previously_logged_scientific_step_changed")
            if args.inspect_only:
                status("inspection-only", available_updates=len(rows),
                       scalar_keys=sorted(set().union(*(set(values) for _, values, _ in rows))) if rows else [],
                       public_config=public_config)
                return
            for update, values, scientific in rows:
                if update <= enqueued:
                    continue
                need(update == enqueued + 1, "sidecar_cannot_skip_an_update")
                if session is None:
                    if swanlab is None:
                        import swanlab as sdk
                        swanlab = sdk
                        settings = sdk_settings(swanlab)
                    session = swanlab.init(project=args.project, workspace=args.workspace or None,
                        experiment_name="TRACE-VL-history-channel-16K-" + args.arm, group=args.group,
                        job_type="training-scalar-sidecar", config=public_config,
                        logdir=str(state_dir / "swanlog"), mode="online", on_online_error="raise",
                        id=state["cloud_run_id"], resume="allow", reinit=True,
                        settings=settings, callbacks=[], public=False)
                    need(str(session.mode) == "online", "SwanLab_did_not_start_online")
                    state["url"] = str(session.url)
                    status("online", sdk_finished_through_update=state["sdk_finished_through_update"], url=state["url"])
                # Only the newest newly observed update gets a current GPU
                # snapshot. Backfilled historical steps never receive live data.
                if args.gpu_telemetry and update > backfill_boundary and update == len(rows):
                    if time.monotonic() - gpu_attempt >= 30:
                        snapshot, gpu_attempt = gpu_snapshot(), time.monotonic()
                    if snapshot:
                        values = {**values, **snapshot,
                                  "gpu/snapshot_age_seconds": time.monotonic() - gpu_attempt}
                session.log(values, step=update)
                enqueued = update
                pending[str(update)] = scientific
                if len(pending) >= args.flush_updates:
                    flush()
            if session is not None and (args.once or time.monotonic() - last_flush >= args.flush_seconds):
                flush()
            if args.once:
                return
            completed = read(folder / "status.json") if (folder / "status.json").is_file() else {}
            if completed.get("completed") is True and completed.get("update") == config["updates"] and len(rows) == config["updates"]:
                flush()
                status("completed", sdk_finished_through_update=enqueued, url=state.get("url"))
                return
            time.sleep(args.poll_seconds)
        flush()
        status("stopped", sdk_finished_through_update=enqueued)
    except Exception as error:
        # Do not print exception text or a traceback that could embed raw input.
        status("held", error_type=type(error).__name__,
               code="sidecar_failed_no_raw_exception_uploaded")
        raise SystemExit(1)
    finally:
        if session is not None:
            try:
                session.finish()
            except Exception:
                pass
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=(*ARMS, "both"), default="both")
    parser.add_argument("--project", default=os.environ.get("TRACE_SWANLAB_PROJECT", "trace-vl-core"))
    parser.add_argument("--workspace", default=os.environ.get("TRACE_SWANLAB_WORKSPACE", ""))
    parser.add_argument("--group", default="history-channel-16K-20261208")
    parser.add_argument("--poll-seconds", type=float, default=10.)
    parser.add_argument("--flush-updates", type=int, default=32)
    parser.add_argument("--flush-seconds", type=float, default=60.)
    parser.add_argument("--max-seconds", type=float, default=0.)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--sdk-check-only", action="store_true")
    parser.add_argument("--gpu-telemetry", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    need(args.poll_seconds > 0 and args.flush_updates > 0 and args.flush_seconds > 0, "positive_sidecar_intervals_required")
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if args.sdk_check_only:
        privacy_environment()
        import swanlab
        sdk_settings(swanlab)
        print(json.dumps({"sdk_version": str(getattr(swanlab, "__version__", "unknown")),
                          "privacy_settings_accepted": True, "cloud_calls": 0}), flush=True)
        return
    if args.arm != "both":
        worker(args)
        return
    # SwanLab reinit finishes a previous run in one interpreter, so each arm
    # gets an independent tiny CPU-only process and a separate durable state.
    children = []
    try:
        for arm in ARMS:
            command = [sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:], "--arm", arm]
            children.append(subprocess.Popen(command, stdin=subprocess.DEVNULL))
        while not STOP and any(child.poll() is None for child in children):
            if any(child.poll() not in (None, 0) for child in children):
                raise SystemExit(1)
            time.sleep(1)
        if not STOP and any(child.returncode != 0 for child in children):
            raise SystemExit(1)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    main()
