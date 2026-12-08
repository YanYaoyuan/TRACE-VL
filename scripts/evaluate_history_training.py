#!/usr/bin/env python3
"""Complete-only midpoint/final 2x2 evaluation of NEW restricted-QA training.

At256/512/768 use the already registered balanced128-question development
subset; at1024 use all512. Both same-update arm checkpoints and their actual
paired TRAIN order are authenticated before inference. No quality summary is
produced until all four full/drop cells are complete. Midpoint observations do
not automatically stop training or select a checkpoint.
"""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import gc
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import subprocess
from pathlib import Path
import sys
import tempfile
import time

SCHEMA = "trace-history-training-2x2-dev-v1"
PARSER = "whitespace-strip-then-exact-single-uppercase-A-E-within-options-v1"
ARMS = ("capacity", "protected")
POLICIES = ("full", "drop_old_visual")


def need(value, code):
    if not value:
        raise ValueError(code)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        need(path.read_bytes() == data, "immutable_history_evaluation_output_changed")
        return
    fd, name = tempfile.mkstemp(prefix=".history-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            need(path.read_bytes() == data, "immutable_history_evaluation_race_differs")
    finally:
        temporary.unlink(missing_ok=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def parse_response(response, options_count):
    need(isinstance(response, str), "raw_model_response_must_be_text")
    stripped = response.strip()
    valid = len(stripped) == 1 and stripped in "ABCDE" and ord(stripped) - 65 < options_count
    return (ord(stripped) - 65 if valid else None), valid


def validate_rows(rows, expected, *, engineering=False):
    need(len(rows) == len({r["id"] for r in rows}) == expected, "all_original_unique_rows_required")
    for row in rows:
        need(isinstance(row.get("source_group"), str) and row["source_group"]
             and isinstance(row.get("options"), list) and 2 <= len(row["options"]) <= 5
             and type(row.get("answer")) is int and 0 <= row["answer"] < len(row["options"]),
             "original_MC_label_options_and_explicit_source_group_required")
        need(row["split"] == ("train" if engineering else "val"), "saved_split_must_remain_original")


def validate_unit(value, identity, row, arm, policy):
    need(value.get("run") == identity["id"] and value.get("id") == row["id"]
         and value.get("source_group") == row["source_group"]
         and value.get("arm") == arm and value.get("policy") == policy
         and value.get("config_sha256") == identity["config_sha256"]
         and value.get("core_sha256") == identity["core_sha256"]
         and value.get("checkpoint_complete_sha256") == identity["checkpoints"][arm]["complete_sha256"]
         and value.get("engineering_only") == identity["engineering_only"]
         and value.get("gold") == row["answer"] and value.get("options_count") == len(row["options"]),
         "saved_history_cell_identity_differs")
    for field in ("option_normalized_gold_nll", "teacher_answer_eos_nll"):
        need(type(value.get(field)) in (int, float) and math.isfinite(value[field]) and value[field] >= 0,
             "saved_history_cell_NLL_not_finite")
    prediction, valid = parse_response(value["raw_response"], len(row["options"]))
    need(value.get("raw_prediction") == prediction and value.get("parser_valid") is valid
         and value.get("raw_accuracy") is (valid and prediction == row["answer"]),
         "saved_history_cell_fixed_raw_parser_differs")


def unit_path(root, row, arm, policy):
    return root / "questions" / arm / policy / (hashlib.sha256(row["id"].encode()).hexdigest() + ".json")


def static_cache_run(helper, run, rows, media_index, manifest_sha, feature_root, config):
    # This is a decoder/cache manifest, NOT a newly trained checkpoint run.
    cfg = dict(run["config"])
    cfg.update(manifest=str(config["manifest"]), training_media_index=str(media_index),
        feature_cache=str(feature_root), legacy_feature_cache_reuse=False,
        feature_cache_max_gib=12, feature_cache_reserve_gib=24,
        native_check=False, decode_workers=1, microbatch_size=1,
        steps=64, pixels=65536, mode="grid", pool_grid=[4, 4], recent_dense_steps=2,
        native_prefix="all", timestamp_policy="native-index-fps",
        native_observation_policy="native-uniform-causal-cap128-min4-v1")
    cache_run = dict(run)
    cache_run.update(config=cfg, manifest_sha256=manifest_sha, ids=[r["id"] for r in rows],
                     videos=helper.training_video_hashes(rows, media_index))
    cache_run["native_observation_binding"] = helper.observation_binding(cache_run)
    return cfg, cache_run


def evaluate_cell(runtime, core, steps, record, row, policy, identity, args):
    bb, net, torch = runtime
    torch.cuda.synchronize(bb.device)
    torch.cuda.reset_peak_memory_stats(bb.device)
    began = time.monotonic()
    raw_at = time.monotonic()
    with torch.no_grad():
        generated, first = core.generate_history_answer(net, steps, record, policy,
            recent_steps=2, max_new_tokens=8, eos_ids=bb.tokenizer.eos_token_id,
            return_first_logits=True)
    torch.cuda.synchronize(bb.device)
    raw_seconds = time.monotonic() - raw_at
    need(first.ndim == 1 and bool(torch.isfinite(first).all()), "finite_first_answer_logits_required")
    letters = [bb.ids(chr(65 + i)) for i in range(5)]
    need(all(len(ids) == 1 for ids in letters) and len({ids[0] for ids in letters}) == 5,
         "A_to_E_must_have_distinct_single_token_IDs")
    token_ids = [ids[0] for ids in letters[:len(row["options"])]]
    option_logits = first[token_ids].float()
    option_log_probs = option_logits.log_softmax(-1)
    nll = float(-option_log_probs[row["answer"]])
    teacher_at = time.monotonic()
    with torch.no_grad():
        logits, targets, architecture = core.history_answer_logits(net, steps, record, policy, recent_steps=2)
        need(logits.ndim == 3 and logits.shape[:2] == (1, 2) and targets.shape == (2,)
             and int(targets[0]) == token_ids[row["answer"]]
             and type(net.answer_end_token_id) is int and int(targets[1]) == net.answer_end_token_id
             and bool(torch.isfinite(logits).all()), "finite_gold_letter_plus_EOS_teacher_logits_required")
        teacher_nll = float(torch.nn.functional.cross_entropy(logits[0], targets))
    torch.cuda.synchronize(bb.device)
    teacher_seconds = time.monotonic() - teacher_at
    need(math.isfinite(nll) and nll >= 0 and math.isfinite(teacher_nll) and teacher_nll >= 0,
         "finite_nonnegative_choice_and_teacher_NLL_required")
    prediction, valid = parse_response(generated["response"], len(token_ids))
    option_prediction = int(option_logits.argmax())
    audit = generated["history_attention"]
    need(audit["history_FA_policy"] == policy and audit["full_attention_layers"] == [3, 7, 11, 15, 19, 23, 27, 31]
         and audit["native_linear_and_protected_states_unchanged"] is True
         and audit["pruned_before_any_question_token"] is True
         and audit["original_MRoPE_retained"] is True
         and audit["constant_memory_streaming_claim"] is False,
         "frozen_full_attention_history_intervention_contract_required")
    need(all(architecture[k] == v for k, v in audit.items()), "generation_teacher_history_geometry_differs")
    dense_visual_tokens = sum(int(step.grid[0]) * int(step.grid[1]) for step in steps)
    emitted_visual_tokens = sum(architecture["visual_tokens_per_step"])
    native_tokens = int(record["native_layout"].inputs["input_ids"].shape[1])
    actual_prefix_tokens = native_tokens - (dense_visual_tokens - emitted_visual_tokens)
    need(actual_prefix_tokens > audit["prefill_tokens"] > 0, "actual_prefix_and_QA_suffix_token_counts_required")
    architecture = {**architecture, "prefix_tokens": actual_prefix_tokens,
        "native_dense_prefix_tokens": native_tokens, "native_dense_visual_tokens": dense_visual_tokens,
        "emitted_visual_tokens": emitted_visual_tokens,
        "question_suffix_tokens": actual_prefix_tokens - audit["prefill_tokens"],
        "teacher_total_LM_input_tokens": actual_prefix_tokens + int(targets.numel()) - 1,
        "raw_greedy_total_LM_input_tokens": actual_prefix_tokens + max(0, generated["predicted_tokens"] - 1)}
    return {"run": identity["id"], "id": row["id"], "source_group": row["source_group"],
        "arm": args.current_arm, "policy": policy, "gold": row["answer"],
        "options_count": len(token_ids), "mixture_family": row.get("mixture_family"), "task": row.get("task"),
        "option_normalized_gold_nll": nll, "teacher_answer_eos_nll": teacher_nll,
        "option_token_ids": token_ids, "option_logits": option_logits.cpu().tolist(),
        "option_prediction": option_prediction, "option_accuracy": option_prediction == row["answer"],
        "raw_response": generated["response"], "raw_prediction": prediction,
        "parser_valid": valid, "raw_accuracy": valid and prediction == row["answer"],
        "raw_parser": PARSER, "generation": generated, "history_attention": audit,
        "architecture": architecture, "observation": record["native_layout"].audit,
        "checkpoint_complete_sha256": identity["checkpoints"][args.current_arm]["complete_sha256"],
        "core_sha256": identity["core_sha256"], "config_sha256": identity["config_sha256"],
        "engineering_only": args.engineering_only, "quality_scored": not args.engineering_only,
        "timing": {"raw_greedy_seconds": raw_seconds, "teacher_answer_eos_seconds": teacher_seconds,
            "cell_seconds": time.monotonic() - began,
            "peak_allocated_GiB": torch.cuda.max_memory_allocated(bb.device) / (1 << 30),
            "peak_reserved_GiB": torch.cuda.max_memory_reserved(bb.device) / (1 << 30)},
        "first_vocab_argmax": int(first.argmax()), "teacher_answer_tokens": int(targets.numel()),
        "teacher_vs_generation_first_max_abs_gap_descriptive": float((logits[0, 0] - first).abs().max())}


def registered_midpoint(rows):
    """Same prospectively registered source-round-robin algorithm as launcher."""
    selected = []
    for family in ("general", "temporal"):
        groups = {}
        for row in rows:
            if row["mixture_family"] == family:
                groups.setdefault(row["source_group"], []).append(row)
        sources = sorted(groups, key=lambda source: digest([23, source]))
        for group in groups.values():
            group.sort(key=lambda row: digest([23, row["id"]]))
        family_ids, offset = [], 0
        while len(family_ids) < 64:
            added = 0
            for source in sources:
                if offset < len(groups[source]):
                    family_ids.append(groups[source][offset]["id"])
                    added += 1
                    if len(family_ids) == 64:
                        break
            need(added > 0, "midpoint_subset_requires64_unique_rows_per_family")
            offset += 1
        selected.extend(family_ids)
    return sorted(selected)


def source_binding(args, config, repo):
    relative = [str(Path(__file__).resolve().relative_to(repo)), "scripts/train_history_channel.py",
        "scripts/launch_history_channel_training.py", config["history_core"]["path"]]
    need(len(set(relative)) == len(relative), "distinct_source_dependencies_required")
    hashes = {name: sha(repo / name) for name in relative}
    if args.source_commit is not None:
        need(re.fullmatch(r"[0-9a-f]{40}", args.source_commit), "full_evaluation_source_commit_required")
        for name in relative:
            committed = subprocess.check_output(["git", "-C", str(repo), "show", args.source_commit + ":" + name],
                timeout=60)
            need((repo / name).read_bytes() == committed, "actual_evaluation_source_must_match_pinned_commit")
    return hashes


def paired_snapshot(root, config_path, config, update, launcher):
    proof = launcher.paired_engineering_or_training_audit(root, config_path, config, update)
    orders, checkpoints = {}, {}
    for arm in ARMS:
        folder = root / "train" / arm
        cp = folder / f"checkpoint-{update:06d}"
        run, receipt = read(folder / "run.json"), read(cp / "complete.json")
        need(receipt["update"] == update and run["protocol"] == "trace-history-channel-joint-QA-v1",
             "new_training_same_update_arm_snapshot_required")
        prefix = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines() if line.strip()]
        prefix = [entry for entry in prefix if entry["update"] <= update]
        order = [entry["question_ids_by_rank"] for entry in prefix]
        orders[arm] = digest(order)
        checkpoints[arm] = {"path": str(cp), "complete_sha256": sha(cp / "complete.json"),
            "adapter_sha256": receipt["adapter_sha256"], "training_run": run["id"],
            "training_schedule_sha256": run["protected_state_schedule_sha256"]}
    need(orders["capacity"] == orders["protected"], "actual_paired_TRAIN_prefix_ID_order_must_match")
    return {"audit": proof, "actual_training_ID_prefix_sha256": orders["capacity"],
        "checkpoints": checkpoints, "quality_read": False, "snapshot_update": update}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-config", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--update", type=int, choices=(256, 512, 768, 1024), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--gpu", default="cuda:0")
    parser.add_argument("--ids-file", type=Path)
    parser.add_argument("--source-commit")
    args = parser.parse_args()
    os.umask(0o077)
    sys.dont_write_bytecode = True
    need(args.shards == 4 and 0 <= args.shard < 4, "four_fixed_development_shards_required")
    config = read(args.training_config)
    repo = Path(__file__).resolve().parents[1]
    need(config["schema"] == "trace-history-channel-training-v1"
         and config["protocol"] == "trace-history-channel-joint-QA-v1"
         and config["arms"] == list(ARMS) and config["attention_policy"] == "drop_old_visual",
         "new_restricted_QA_training_config_required")
    training_root = args.run_root.resolve()
    need(training_root == Path(config["run_root"]).resolve(), "same_immutable_new_training_root_required")
    sources = source_binding(args, config, repo)
    core_path = repo / config["history_core"]["path"]
    need(sha(core_path) == config["history_core"]["sha256"], "explicit_history_core_pin_required")
    launcher = load_module("trace_history_midpoint_paired_audit", repo / "scripts/launch_history_channel_training.py")
    snapshot = paired_snapshot(training_root, args.training_config, config, args.update, launcher)
    t = config["training"]
    for name in ("dev_manifest", "dev_media_index"):
        need(sha(t[name]) == t[name + "_sha256"], "frozen512_development_asset_pin_changed")
    raw_rows = [json.loads(line) for line in Path(t["dev_manifest"]).read_text().splitlines() if line.strip()]
    raw_rows.sort(key=lambda row: row["id"])
    validate_rows(raw_rows, 512)
    need(Counter(len(r["options"]) for r in raw_rows) == {4: 255, 2: 1, 5: 256}
         and Counter(r.get("mixture_family") for r in raw_rows) == {"general": 256, "temporal": 256},
         "original_frozen512_MC_population_required")
    selection_path = args.ids_file or training_root / "private/midpoint-128-IDs.json"
    if args.update == 1024:
        ids = [row["id"] for row in raw_rows]
        selection_sha = None
    else:
        need(selection_path.is_file(), "prospectively_registered_midpoint_ID_receipt_required")
        registration = read(selection_path)
        ids = registered_midpoint(raw_rows)
        need(registration.get("ids") == ids and registration.get("questions") == 128
             and registration.get("seed") == 23 and registration.get("general") == 64
             and registration.get("temporal") == 64
             and registration.get("selection_uses_labels_or_correctness") is False
             and registration.get("dev_manifest_sha256") == t["dev_manifest_sha256"],
             "registered_balanced128_selection_must_recompute_exactly")
        selection_sha = sha(selection_path)
    selected_set = set(ids)
    selected = [row for row in raw_rows if row["id"] in selected_set]
    need(len(selected) == len(ids) == (512 if args.update == 1024 else 128), "complete_fixed_evaluation_ID_set_required")
    args.engineering_only = False
    identity = {"schema": SCHEMA, "config_sha256": sha(args.training_config),
        "core_sha256": config["history_core"]["sha256"], "evaluator_sha256": sha(__file__),
        "source_dependencies": sources, "source_commit": args.source_commit,
        "training_root": str(training_root), "checkpoint_update": args.update,
        "subset_count": len(ids), "questions_per_cell": len(ids),
        "ids": ids, "selected_ids_sha256": digest(ids), "selection_receipt_sha256": selection_sha,
        "source_group_by_id": {row["id"]: row["source_group"] for row in selected},
        "checkpoints": snapshot["checkpoints"], "paired_snapshot_sha256": digest(snapshot),
        "actual_training_ID_prefix_sha256": snapshot["actual_training_ID_prefix_sha256"],
        "manifest_sha256": t["dev_manifest_sha256"], "media_index_sha256": t["dev_media_index_sha256"],
        "arms": list(ARMS), "attention_policies": list(POLICIES), "shards": 4,
        "raw_parser": PARSER, "max_new_tokens": 8, "forced_options": False,
        "choice_primary": "first_answer_token_gold_choice_NLL_logsoftmax_over_original_option_letter_IDs",
        "teacher_secondary": "mean_gold_answer_and_EOS_token_cross_entropy",
        "engineering_only": False, "quality_scored": True, "partial_aggregate_quality_read": False,
        "midpoint_used_to_stop_or_select": False, "history_dependency_strata": "unknown; family proxies only",
        "fresh_cache_per_question_policy_and_scoring_path": True,
        "constant_memory_streaming_claim": False, "E_only_history_channel_claim": False}
    identity["id"] = digest(identity)
    out = args.out.resolve()
    root = out / "private"
    root.mkdir(parents=True, exist_ok=True)
    write_new(out / "run.json", identity)
    write_new(root / "config.frozen.json", config)
    write_new(root / "paired-training-snapshot.json", snapshot)
    lock = (root / f".shard-{args.shard}.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    shard = selected[args.shard::4]
    trainer = load_module("trace_history_midpoint_new_model_loader", repo / "scripts/train_history_channel.py")
    # No model import occurs before the paired checkpoint/split/selection checks.
    for arm in ARMS:
        todo_ids = set()
        for row in shard:
            for policy in POLICIES:
                path = unit_path(root, row, arm, policy)
                if path.exists():
                    validate_unit(read(path), identity, row, arm, policy)
                else:
                    todo_ids.add(row["id"])
        if not todo_ids:
            continue
        bb = net = samples = torch = None
        original_new_cache = None
        previous = [None]
        try:
            checkpoint = snapshot["checkpoints"][arm]["path"]
            device = "cuda:" + args.gpu if args.gpu.isdigit() else args.gpu
            bb, net, run, receipt, loaded = trainer.load_history_model(args.training_config, checkpoint, device)
            need(receipt["update"] == args.update and run["protected_state_arm"] == arm
                 and loaded["exact_checkpoint_copy"] is True
                 and loaded["default_generation_history_FA_policy"] == "drop_old_visual",
                 "exact_new_policy_checkpoint_loader_required")
            torch = importlib.import_module("torch")
            helper = importlib.import_module("trace_vl.core_vlm.protected_state_training")
            data = importlib.import_module("trace_vl.core_vlm.data")
            all_rows = sorted(data.read_split(Path(t["dev_manifest"]), "val"), key=lambda row: row["id"])
            need([row["id"] for row in all_rows] == [row["id"] for row in raw_rows],
                 "saved_split_native_normalization_must_preserve_all512_original_IDs")
            normalized = {row["id"]: row for row in all_rows}
            cfg, cache_run = static_cache_run(helper, run, all_rows, t["dev_media_index"],
                t["dev_manifest_sha256"], training_root / "development-evaluation-features",
                {"manifest": t["dev_manifest"]})
            # All512 IDs define this numeric identity at every checkpoint, even
            # when the midpoint reads its prospectively fixed128. Arm, optimizer
            # and checkpoint update do not affect the frozen vision producer.
            write_new(training_root / "private/development-evaluation-feature-binding.json", {
                "manifest_sha256": cache_run["manifest_sha256"], "ids": cache_run["ids"],
                "videos": cache_run["videos"], "model": cache_run["model"], "code": cache_run["code"],
                "native_observation_binding": cache_run["native_observation_binding"],
                "diagnostic_cache_only": True, "checkpoint_training_run_unchanged": True,
                "legacy_numeric_cache_reused": False, "arm_and_update_excluded_from_numeric_identity": True,
                "maximum_cache_GiB": 12, "filesystem_reserve_GiB": 24})
            samples = helper.training_samples(bb, cfg, all_rows, cache_run)
            core = load_module("trace_history_midpoint_explicit_policy", core_path)
            original_new_cache = bb.new_cache
            events = [0]
            def fresh_cache():
                cache = original_new_cache()
                need(cache is not previous[0] and int(cache.get_seq_length()) == 0
                     and not getattr(cache, "_trace_protected_state_slots", {}), "fresh_independent_midpoint_QA_cache_required")
                previous[0] = cache
                events[0] += 1
                return cache
            bb.new_cache = fresh_cache
            args.current_arm = arm
            for raw in shard:
                if raw["id"] not in todo_ids:
                    continue
                row = normalized[raw["id"]]
                at = time.monotonic()
                with torch.no_grad():
                    steps, record = samples.batch([row])[0]
                torch.cuda.synchronize(bb.device)
                preparation_seconds = time.monotonic() - at
                for policy in POLICIES:
                    path = unit_path(root, row, arm, policy)
                    if path.exists():
                        continue
                    before = events[0]
                    value = evaluate_cell((bb, net, torch), core, steps, record, row, policy, identity, args)
                    need(events[0] == before + 2, "separate_fresh_raw_and_teacher_caches_per_cell_required")
                    value["fresh_cache_events"] = 2
                    value["checkpoint_update"] = args.update
                    value["timing"]["sample_features_seconds"] = preparation_seconds
                    validate_unit(value, identity, row, arm, policy)
                    write_new(path, value)
                    previous[0] = None
                    print(json.dumps({"schema": SCHEMA, "arm": arm, "policy": policy,
                        "shard": args.shard, "checkpoint_update": args.update,
                        "completed_one": True, "partial_quality_read": False}), flush=True)
                del steps, record
            write_new(root / f"complete-{arm}-shard-{args.shard}.json", {
                "run": identity["id"], "arm": arm, "shard": args.shard, "complete": True,
                "checkpoint_update": args.update, "quality_aggregate_read": False,
                "selected_ids": [row["id"] for row in shard], "all_two_policies_present": True,
                "checkpoint_complete_sha256": snapshot["checkpoints"][arm]["complete_sha256"]})
        finally:
            previous[0] = None
            if bb is not None and original_new_cache is not None:
                bb.new_cache = original_new_cache
            if net is not None:
                net.close()
            # Clear every closure/bound method that could retain the old GPU
            # model before loading the second arm in this same shard process.
            samples = net = bb = original_new_cache = None
            gc.collect()
            if torch is not None:
                torch.cuda.empty_cache()
    print(json.dumps({"schema": SCHEMA, "shard": args.shard, "checkpoint_update": args.update,
        "complete": True, "partial_quality_read": False}), flush=True)


if __name__ == "__main__":
    main()
