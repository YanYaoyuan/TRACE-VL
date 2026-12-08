"""Own four A100s for the authorized paired restricted-history QA training run.

CP2 is an engineering/autograd check, not a quality gate. Resume those same
optimizers into one-pass 1024-update training, interleaving paired256 milestones.
Mid/final evaluation requires a separately committed, pinned evaluation plan;
no absent or unimplemented evaluator is guessed or launched.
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
import time
import traceback

ARMS = ("capacity", "protected")
EXPECTED_ROOT = Path("/data/yyy/tracevl-runs/history-channel-training-20261208-001")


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


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write(path, value, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if immutable and path.exists():
        need(path.read_text() == raw, "immutable_training_receipt_changed")
        return
    temporary = path.with_name(path.name + ".partial-" + str(os.getpid()))
    temporary.write_text(raw)
    temporary.replace(path)


def git_bytes(repo, commit, path):
    return subprocess.check_output(["git", "-C", str(repo), "show", commit + ":" + str(path)], timeout=60)


def authenticate(args):
    repo = Path(__file__).resolve().parents[1]
    config_path, config = args.config.resolve(), read(args.config)
    need(re.fullmatch(r"[0-9a-f]{40}", args.source_commit), "exact_training_source_commit_required")
    trainer = repo / "scripts/train_history_channel.py"
    core = repo / config["history_core"]["path"]
    candidate_monitor = args.monitor_script or repo / "scripts/monitor_history_channel.py"
    args.monitor_script = candidate_monitor.resolve() if candidate_monitor.is_file() else None
    paths = [Path(__file__).resolve(), config_path, trainer, core]
    if args.monitor_script:
        paths.append(args.monitor_script)
    for path in paths:
        need(path.is_relative_to(repo) and path.read_bytes() == git_bytes(repo, args.source_commit, path.relative_to(repo)),
             "actual_training_worktree_source_must_match_commit")
    need(sha(core) == config["history_core"]["sha256"], "history_core_source_pin_changed")
    need(config.get("protocol") == "trace-history-channel-joint-QA-v1"
         and Path(config["run_root"]).resolve() == EXPECTED_ROOT
         and config.get("arms") == list(ARMS) and config.get("world_size") == 4
         and config.get("attention_policy") == "drop_old_visual" and config.get("recent_steps") == 2,
         "new_paired_restricted_history_training_identity_required")
    t = config["training"]
    fixed = {"updates": 1024, "global_batch": 16, "microbatch_size": 1, "accumulation": 4,
             "qualified_TRAIN_examples": 16384, "save_every": 64, "memory_cap_gib": 39,
             "lora_rank": 32, "lora_alpha": 64, "gradient_checkpointing": False,
             "fresh_optimizer": True, "feature_cache_max_gib": 12, "feature_cache_reserve_gib": 24}
    need(all(t.get(k) == v for k, v in fixed.items()), "fixed_onepass_B1_acc4_r32_training_recipe_required")
    stage = Path(config["original_stage"]).resolve()
    binding = read(stage / "stage-binding.json")
    need(binding.get("git_commit") == config["original_training_source_commit"]
         and binding.get("bundle_sha256") == config["original_stage_bundle_sha256"]
         == sha(stage / "bundle-manifest.json")
         and Path(config["source_root"]).resolve() == stage / "model", "immutable_original_model_source_required")
    for name, expected in read(stage / "bundle-manifest.json")["files"].items():
        relative = Path(name)
        need(not relative.is_absolute() and ".." not in relative.parts
             and sha(stage / relative) == expected, "original_source_member_changed_before_import")
    spec = importlib.util.spec_from_file_location("history_original_contract", stage / "orchestration/controller.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    need(original.verify_package(stage) == config["original_stage_bundle_sha256"], "old_model_bundle_changed")
    for field in ("manifest", "media_index", "dev_manifest", "dev_media_index", "data_complete"):
        need(sha(t[field]) == t[field + "_sha256"], "qualified_existing_data_changed")
    need(sha(config["backend_contract"]) == config["backend_contract_sha256"], "native_backend_contract_changed")
    data = read(t["data_complete"])
    need(data.get("complete") is True and data.get("passed") is True
         and data.get("train_examples") == data.get("train_unique_ids") == 16384
         and data.get("dev_examples") == 512 and data.get("repeated_question_padding") == 0,
         "existing_qualified_onepass16K_receipt_required")
    return repo, config_path, config, trainer, original


def checkpoint(root, arm, update):
    folder = root / "train" / arm
    path = folder / ("checkpoint-" + format(update, "06d"))
    if not (path / "complete.json").exists():
        return None
    run, receipt = read(folder / "run.json"), read(path / "complete.json")
    need(run.get("id") == digest({k: v for k, v in run.items() if k != "id"})
         and run.get("protocol") == "trace-history-channel-joint-QA-v1"
         and run.get("protected_state_arm") == arm
         and receipt.get("run") == run["id"] and receipt.get("update") == update,
         "new_run_checkpoint_identity_changed")
    need(receipt.get("files") and "training.pt" in receipt["files"], "optimizer_and_RNG_checkpoint_required")
    for name, expected in receipt["files"].items():
        relative = Path(name)
        need(not relative.is_absolute() and ".." not in relative.parts and sha(path / relative) == expected,
             "checkpoint_successor_file_hash_changed")
    return {"run": run, "receipt": receipt, "complete_sha256": sha(path / "complete.json")}


def paired_engineering_or_training_audit(root, config_path, config, target):
    result, orders = {}, {}
    for arm in ARMS:
        item = checkpoint(root, arm, target)
        need(item is not None, "both_complete_paired_checkpoints_required")
        run = item["run"]
        need(run.get("protocol_sha256") == sha(config_path)
             and run.get("trainer_sha256") == sha(Path(__file__).resolve().parent / "train_history_channel.py")
             and run.get("external_history_core_sha256") == config["history_core"]["sha256"],
             "checkpoint_frozen_training_config_or_core_changed")
        folder = root / "train" / arm
        initial = read(folder / "initialization.json")
        need(initial.get("id") == run["id"] and initial.get("gates_zero") is True and initial.get("fresh_optimizer") is True
             and initial.get("parent_subblocks_exact") is True
             and initial.get("parent_lora_migration", {}).get("passed") is True,
             "common_parent_zero_gate_and_fresh_optimizer_required")
        metrics = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines() if line.strip()]
        selected = [m for m in metrics if m["update"] <= target]
        need([m["update"] for m in selected] == list(range(1, target + 1)), "contiguous_training_updates_required")
        for m in selected:
            need(m.get("effective_batch_size") == 16 and m.get("microbatch_size") == 1
                 and m.get("accumulation") == 4 and math.isfinite(m["loss"])
                 and m.get("peak_allocated_gib_max", 100) <= 39
                 and m.get("peak_reserved_gib_max", 100) <= 39,
                 "actual_global16_finite39GiB_training_required")
            for key in ("lora_gradient_norm_after_clip", "protected_state_gradient_norm_after_clip",
                        "lora_parameter_update_l2", "protected_state_parameter_update_l2",
                        "new_rank_gradient_norm_after_clip", "mlp_gradient_norm_after_clip",
                        "new_rank_parameter_update_l2", "mlp_parameter_update_l2"):
                need(type(m.get(key)) in (int, float) and math.isfinite(m[key]) and m[key] > 0,
                     "LoRA_and_core_gates_must_train")
            ids = m.get("question_ids_by_rank", [])
            need(len(ids) == 4 and all(len(chunk) == 4 for chunk in ids), "actual_four_rank_global_question_order_required")
        if target == 2:
            for rank in range(4):
                for update in (1, 2):
                    proof = read(folder / ("cached-gradient-update" + str(update) + "-rank" + str(rank) + ".json"))
                    need(proof.get("passed") is True and proof.get("run") == run["id"]
                         and proof.get("update") == update and proof.get("fresh_cache_events") == 4
                         and proof.get("native_GDN_prefix_state_autograd") is True
                         and proof.get("protected_E_autograd") == (arm == "protected")
                         and len(proof.get("microstep_proofs", [])) == 4,
                         "actual_cached_prefix_and_core_autograd_proof_required")
        order = [qid for m in selected for chunk in m["question_ids_by_rank"] for qid in chunk]
        need(len(order) == len(set(order)) == target * 16, "onepass_no_repeated_padding_required")
        if target == 1024:
            need(set(order) == set(run["ids"]) and len(run["ids"]) == 16384,
                 "final_onepass_must_cover_entire_frozen_TRAIN_set")
        orders[arm] = order
        result[arm] = {"run": run["id"], "complete_sha256": item["complete_sha256"],
                       "schedule_sha256": run["protected_state_schedule_sha256"]}
    need(orders["capacity"] == orders["protected"]
         and result["capacity"]["schedule_sha256"] == result["protected"]["schedule_sha256"],
         "paired_arms_must_use_identical_actual_ID_order")
    return {"complete": True, "passed": True, "target_update": target, "arms": result,
        "same_actual_ID_order": True, "unique_TRAIN_questions": target * 16,
        "quality_scored": False, "accuracy_gate": False, "config_sha256": sha(config_path)}


def midpoint_ids(config, out):
    rows = [json.loads(line) for line in Path(config["training"]["dev_manifest"]).read_text().splitlines() if line.strip()]
    selected = []
    for family in ("general", "temporal"):
        groups = {}
        for row in rows:
            if row["mixture_family"] == family:
                groups.setdefault(row["source_group"], []).append(row)
        ordered = sorted(groups, key=lambda source: digest([23, source]))
        for values in groups.values():
            values.sort(key=lambda row: digest([23, row["id"]]))
        family_ids, offset = [], 0
        while len(family_ids) < 64:
            added = 0
            for source in ordered:
                if offset < len(groups[source]):
                    family_ids.append(groups[source][offset]["id"])
                    added += 1
                    if len(family_ids) == 64:
                        break
            need(added > 0, "balanced128_dev_subset_requires64_each_family")
            offset += 1
        selected.extend(family_ids)
    path = out / "private/midpoint-128-IDs.json"
    write(path, {"ids": sorted(selected), "questions": 128, "seed": 23,
        "general": 64, "temporal": 64, "selection_uses_labels_or_correctness": False,
        "dev_manifest_sha256": config["training"]["dev_manifest_sha256"],
        "selection": "source-hash order, round-robin source groups within each family, question-hash tie order"}, True)
    return path


def main(args):
    os.umask(0o077)
    repo, config_path, config, trainer, original = authenticate(args)
    out = Path(config["run_root"])
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".controller.lock").open("a") as owner:
        fcntl.flock(owner.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(out / "private/launch-binding.json", {"source_commit": args.source_commit,
            "config_sha256": sha(config_path), "trainer_sha256": sha(trainer), "controller_sha256": sha(__file__),
            "history_core_sha256": config["history_core"]["sha256"], "original_source_unchanged": True,
            "monitor_script_sha256": sha(args.monitor_script) if args.monitor_script else None}, True)
        ids_file = midpoint_ids(config, out)
        attempt = out / "private/logs" / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + str(os.getpid()))
        attempt.mkdir(parents=True)
        monitor, monitor_log = None, None

        def status(phase, **extra):
            value = {"phase": phase, "unix": time.time(), "pid": os.getpid(), "source_commit": args.source_commit,
                "config_sha256": sha(config_path), "target_updates_per_arm": 1024, "per_rank_cap_GiB": 39,
                "quality_stop_or_model_selection": False, "unrelated_processes_stopped": 0,
                "monitor_pid": monitor.pid if monitor is not None else None,
                "monitor_exit_code": monitor.poll() if monitor is not None else None, **extra}
            write(out / "status.json", value)
            print(json.dumps(value), flush=True)

        def interrupted(signum, _frame):
            raise KeyboardInterrupt("owned_training_supervisor_signal_" + str(signum))

        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)

        def run(name, commands, devices, timeout):
            children, began, heartbeat = [], time.monotonic(), time.monotonic()
            try:
                for i, command in enumerate(commands):
                    log = (attempt / (name + "-" + str(i) + ".private.log")).open("ab", buffering=0)
                    try:
                        child = subprocess.Popen(command, cwd=repo, env=original.clean_env(config, devices[i]),
                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    except BaseException:
                        log.close()
                        raise
                    children.append((child, log))
                write(attempt / (name + ".json"), {"commands": commands, "devices": devices,
                    "child_pids": [p.pid for p, _ in children], "timeout_seconds": timeout}, True)
                status(name, child_pids=[p.pid for p, _ in children], timeout_seconds=timeout)
                while True:
                    codes = [child.poll() for child, _ in children]
                    need(all(code in (None, 0) for code in codes), "owned_phase_failed_" + name)
                    if all(code == 0 for code in codes):
                        return
                    need(time.monotonic() - began < timeout, "owned_phase_timeout_" + name)
                    if time.monotonic() - heartbeat >= 30:
                        status(name, child_pids=[p.pid for p, _ in children], child_exit_codes=codes,
                               elapsed_seconds=time.monotonic() - began)
                        heartbeat = time.monotonic()
                    time.sleep(1)
            finally:
                for child, log in children:
                    try:
                        if child.poll() is None:
                            need(os.getpgid(child.pid) == child.pid, "owned_training_process_group_required")
                            os.killpg(child.pid, signal.SIGTERM)
                            try:
                                child.wait(timeout=20)
                            except subprocess.TimeoutExpired:
                                os.killpg(child.pid, signal.SIGKILL)
                                child.wait(timeout=20)
                    finally:
                        log.close()

        def evaluate(phase, update):
            plan_path = args.evaluation_plan or out / "private/evaluation-plan.json"
            began = time.monotonic()
            while not plan_path.exists() or phase not in read(plan_path):
                status("awaiting-pinned-" + phase + "-evaluator", paired_update=update, evaluation_plan=str(plan_path))
                need(time.monotonic() - began < 172800, "evaluation_entry_not_ready_no_unimplemented_command_launched")
                time.sleep(30)
            plan = read(plan_path)
            need(plan.get("training_config_sha256") == sha(config_path), "evaluation_plan_training_binding_changed")
            block = plan[phase]
            entry_repo, commit = Path(block["repo_root"]).resolve(), block["source_commit"]
            need(re.fullmatch(r"[0-9a-f]{40}", commit), "pinned_evaluation_source_commit_required")
            entry = entry_repo / block["entry"]
            need(entry.is_relative_to(entry_repo) and sha(entry) == block["entry_sha256"]
                 and entry.read_bytes() == git_bytes(entry_repo, commit, entry.relative_to(entry_repo)),
                 "implemented_committed_evaluator_required")
            write(out / ("private/evaluator-" + phase + ".json"), block, True)
            target = out / "evaluations" / phase / ("checkpoint-" + format(update, "06d"))
            mapping = {"config": str(config_path), "run_root": str(out), "update": str(update),
                       "ids_file": str(ids_file), "output": str(target)}
            shards = block.get("shards", 4)
            need(shards in (1, 4), "bounded_evaluation_shards_required")
            commands = [[config["python"], "-B", str(entry)] + [arg.format_map({**mapping, "shard": str(i)})
                for arg in block["argv"]] for i in range(shards)]
            run(phase + "-" + str(update), commands, [str(i) for i in range(shards)], 172800)
            if block.get("scorer"):
                score = block["scorer"]
                entry = entry_repo / score["entry"]
                need(entry.is_relative_to(entry_repo) and sha(entry) == score["entry_sha256"]
                     and entry.read_bytes() == git_bytes(entry_repo, commit, entry.relative_to(entry_repo)),
                     "implemented_committed_complete_only_scorer_required")
                run(phase + "-score-" + str(update), [[config["python"], "-B", str(entry)]
                    + [arg.format_map(mapping) for arg in score["argv"]]], [""], 7200)
            write(target / "supervisor-completion.json", {"complete": True, "paired_update": update,
                "training_config_sha256": sha(config_path), "evaluation_plan_sha256": digest(block),
                "quality_used_to_stop_or_select": False}, True)

        def train_to(arm, update):
            if checkpoint(out, arm, update):
                return
            status("preflight-training-" + arm, target_update=update, **original.shared_capacity({
                **config, "resources": config["resources"]}))
            free = os.statvfs(out)
            need(free.f_bavail * free.f_frsize >= 24 * 2**30, "owned_training_disk_reserve_required")
            command = [config["python"], "-B", "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
                "--nproc_per_node=4", str(trainer), "--config", str(config_path), "--out", str(out / "train" / arm),
                "--arm", arm, "--stop-after", str(update)]
            run("training-" + arm + "-to" + str(update), [command], ["0,1,2,3"],
                config["timeouts"]["CP2_arm_seconds" if update == 2 else "training_block_seconds"])
            need(checkpoint(out, arm, update), "complete_owned_checkpoint_required_after_training")

        try:
            if args.monitor_script:
                monitor_root = out / "monitoring/swanlab"
                monitor_root.mkdir(parents=True, exist_ok=True)
                monitor_log = (attempt / "swanlab-monitor.private.log").open("ab", buffering=0)
                command = [config["python"], "-B", str(args.monitor_script), "--run-root", str(out),
                    "--state-dir", str(monitor_root), "--project", "trace-vl-core",
                    "--group", "history-channel-16K-20261208", "--gpu-telemetry"]
                try:
                    monitor = subprocess.Popen(command, cwd=repo, env=original.clean_env(config, ""),
                        stdin=subprocess.DEVNULL, stdout=monitor_log, stderr=subprocess.STDOUT, start_new_session=True)
                    write(attempt / "swanlab-monitor-launch.json", {"pid": monitor.pid, "command": command,
                        "source_sha256": sha(args.monitor_script), "new_group": "history-channel-16K-20261208",
                        "training_continues_if_cloud_upload_fails": True}, True)
                except OSError as error:
                    # The monitoring sidecar is observability, never a quality
                    # or cloud-network prerequisite for authorized training.
                    write(attempt / "monitor-start-error.json", {"nonfatal": True, "error_type": type(error).__name__})
            for arm in ARMS:
                train_to(arm, 2)
            write(out / "paired-CP2-audit.json", paired_engineering_or_training_audit(out, config_path, config, 2), True)
            status("CP2-engineering-passed-autostart-long", accuracy_gate=False)
            for update in (256, 512, 768, 1024):
                for arm in ARMS:
                    train_to(arm, update)
                write(out / ("paired-update" + str(update) + "-audit.json"),
                    paired_engineering_or_training_audit(out, config_path, config, update), True)
                evaluate("midpoint" if update < 1024 else "final_dev", update)
            evaluate("official", 1024)
            status("complete", complete=True, passed=True)
        except BaseException as error:
            (attempt / "error.private.txt").write_text(traceback.format_exc())
            status("held", passed=False, error_type=type(error).__name__,
                   hold_code=str(error) if isinstance(error, (ValueError, KeyboardInterrupt)) else "inspect_private_logs")
            raise
        finally:
            if monitor is not None and monitor.poll() is None:
                need(os.getpgid(monitor.pid) == monitor.pid, "owned_monitor_group_required")
                os.killpg(monitor.pid, signal.SIGTERM)
                try:
                    monitor.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(monitor.pid, signal.SIGKILL)
                    monitor.wait(timeout=20)
            if monitor_log is not None:
                monitor_log.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--evaluation-plan", type=Path)
    parser.add_argument("--monitor-script", type=Path, help="Default committed monitor_history_channel.py when present")
    main(parser.parse_args())
