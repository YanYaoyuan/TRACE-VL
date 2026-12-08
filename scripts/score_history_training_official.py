"""Complete-only official OVO scoring for the NEW trained history architecture.

Reuse the pinned public formula/statistics, never the old checkpoint identity.
Both 3035-question populations must exist before any prediction is read.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

ARMS = ("capacity", "protected")
POLICY = "trace-history-channel-trained-official-OVO-v1"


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


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def pinned_sources(repo, commit):
    need(re.fullmatch(r"[a-f0-9]{40}", commit), "exact_official_evaluation_source_commit_required")
    names = ("scripts/score_history_training_official.py", "scripts/evaluate_history_training_official.py",
             "scripts/train_history_channel.py", "src/trace_vl/core_vlm/history_attention.py")
    result = {}
    for name in names:
        path = repo / name
        raw = subprocess.check_output(["git", "-C", str(repo), "show", commit + ":" + name], timeout=60)
        need(path.read_bytes() == raw, "executed_official_source_differs_from_commit")
        result[name] = sha(path)
    return result


def complete_coverage(folder, ids):
    expected = {hashlib.sha256(qid.encode()).hexdigest() + ".json" for qid in ids}
    need(len(ids) == len(set(ids)) == 3035
         and {path.name for path in (Path(folder) / "questions").glob("*.json")} == expected,
         "both_complete3035_populations_required_before_any_quality")


def frozen_statistics(config, base):
    """Import only stateless original formulas after full bundle verification."""
    directory = Path(config["original_stage"]) / "evaluation"
    need(base.verify_package(Path(config["original_stage"]), config["original_stage_bundle_sha256"])
         == config["original_stage_bundle_sha256"], "pinned_original_public_formula_source_required")
    existing = sys.modules.get("evaluate_official")
    need(existing is None or Path(existing.__file__).resolve() == (directory / "evaluate_official.py").resolve(),
         "foreign_original_formula_dependency_forbidden")
    sys.modules["evaluate_official"] = base
    return module_at("history_training_original_public_statistics", directory / "score_official.py")


def architecture_audit(unit):
    audit = unit.get("generation", {}).get("history_attention", {})
    need(audit.get("history_FA_policy") == "drop_old_visual"
         and audit.get("full_attention_layers") == [3, 7, 11, 15, 19, 23, 27, 31]
         and all(audit.get(key) is True for key in ("pruned_before_any_question_token", "original_MRoPE_retained",
             "native_linear_and_protected_states_unchanged", "historical_text_KV_retained", "one_shot_prefill"))
         and audit.get("constant_memory_streaming_claim") is False
         and audit.get("indirect_history_in_GDN_and_retained_KV_removed") is False,
         "actual_executed_new_restricted_history_architecture_required")
    for key in ("prefill_tokens", "retained_KV_tokens_before_question", "dropped_visual_tokens",
                "KV_bytes_before_question_before_pruning", "KV_bytes_before_question_after_pruning"):
        need(type(audit.get(key)) is int and audit[key] >= 0, "measured_new_history_KV_counts_required")
    need(audit["retained_KV_tokens_before_question"] + audit["dropped_visual_tokens"] == audit["prefill_tokens"]
         and audit["absolute_token_offset"] == audit["prefill_tokens"]
         and audit["KV_bytes_before_question_after_pruning"] <= audit["KV_bytes_before_question_before_pruning"],
         "new_history_KV_and_absolute_offsets_inconsistent")
    return audit


def resource_costs(units, old, timing_scope):
    result = old.costs(units)
    for arm in ARMS:
        audits = [architecture_audit(unit) for unit in units[arm]]
        result[arm]["scope"] = timing_scope
        result[arm]["trained_and_executed_FA_policy"] = "drop_old_visual"
        result[arm]["additional_visual_tokens_vs_matched_arm"] = result[arm].pop("new_visual_tokens")
        for key in ("prefill_tokens", "retained_KV_tokens_before_question", "dropped_visual_tokens",
                    "KV_bytes_before_question_before_pruning", "KV_bytes_before_question_after_pruning"):
            values = [audit[key] for audit in audits]
            result[arm][key] = {"min": min(values), "mean": statistics.mean(values), "max": max(values)}
        for key in ("peak_allocated_GiB", "peak_reserved_GiB"):
            values = [unit.get("resources", {}).get(key) for unit in units[arm]]
            if all(type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in values):
                result[arm][key] = {"mean": statistics.mean(values), "maximum": max(values)}
            else:
                result[arm][key] = {"measured": False, "allocator_ceiling_is_not_observed_usage": True}
        result[arm]["complete_visual_prefill_cost_remains"] = True
        token_counts = [unit["architecture"]["actual_greedy_LM_input_tokens"] for unit in units[arm]]
        result[arm]["actual_greedy_LM_input_tokens"] = {"min": min(token_counts),
            "mean": statistics.mean(token_counts), "max": max(token_counts)}
        result[arm]["previous_materialized_frozen_vision_cache_reused"] = True
        result[arm]["current_feature_preparation_cost_separate_from_warm_request_timing"] = True
    return result


def score(config_path, root, source_commit):
    config_path, root = Path(config_path).resolve(), Path(root).resolve()
    repo = Path(__file__).resolve().parents[1]
    sources = pinned_sources(repo, source_commit)
    evaluator = module_at("history_training_new_official_evaluator", repo / "scripts/evaluate_history_training_official.py")
    config, protocol, base = evaluator.authenticate(config_path, root)
    need(evaluator.POLICY == POLICY and config["protocol"] == "trace-history-channel-joint-QA-v1",
         "new_training_official_consumer_required")
    frozen = base.frozen_modules(protocol)
    adapter, dataset = base.population(protocol, frozen)
    ids = [decision.decision_id for decision in dataset.decisions]
    folders = {arm: root / "official" / arm for arm in ARMS}
    for folder in folders.values():
        complete_coverage(folder, ids)
    # No prediction values have been read before both exact coverage checks.
    mapping = base.descriptors(protocol, dataset.decisions, frozen)
    old = frozen_statistics(config, base)
    clusters = old.source_clusters(dataset, mapping)
    audit_path = root / "paired-update1024-audit.json"
    audit = read(audit_path)
    need(audit.get("complete") is True and audit.get("passed") is True
         and audit.get("target_update") == 1024 and audit.get("same_actual_ID_order") is True
         and audit.get("config_sha256") == sha(config_path), "complete_new_matched1024_training_audit_required")
    runs, checkpoints = {}, {}
    for arm in ARMS:
        checkpoint = root / "train" / arm / "checkpoint-001024"
        training, receipt = evaluator.checkpoint_metadata(config_path, config, checkpoint, arm)
        need(audit["arms"][arm]["run"] == training["id"]
             and audit["arms"][arm]["complete_sha256"] == sha(checkpoint / "complete.json"),
             "actual_new_checkpoint_and_paired_audit_must_agree")
        smoke_sha = evaluator.require_smoke(config_path, config, protocol, base, checkpoint, arm)
        expected = evaluator.run_identity(config_path, config, protocol, base, checkpoint, arm, dataset, smoke_sha)
        actual = read(folders[arm] / "run.json")
        need(actual == expected and actual.get("policy") == POLICY
             and actual.get("new_history_training_consumer") is True
             and actual.get("trained_history_FA_policy") == "drop_old_visual", "new_official_run_identity_differs")
        runs[arm] = actual
        checkpoints[arm] = {"training_run": training["id"], "complete_sha256": sha(checkpoint / "complete.json"),
            "parameter_sha256": receipt["adapter_sha256"], "parameter_groups": receipt["parameter_groups"],
            "training_protocol": training["protocol"], "trained_history_FA_policy": "drop_old_visual"}
    units, predictions, hashes = ({arm: [] for arm in ARMS} for _ in range(3))
    paired = []
    for decision in dataset.decisions:
        filename = hashlib.sha256(decision.decision_id.encode()).hexdigest() + ".json"
        pair = {}
        for arm in ARMS:
            path = folders[arm] / "questions" / filename
            value = read(path)
            evaluator.validate_unit(value, runs[arm], decision, mapping[decision.decision_id]["sha256"])
            generation = value["generation"]
            need(set(generation) == evaluator.RAW_GENERATION_FIELDS | {"history_attention"}
                 and value.get("history_attention") == generation["history_attention"],
                 "only_declared_new_architecture_audit_may_extend_raw_generation")
            frozen["common"].validate_generation({key: generation[key] for key in evaluator.RAW_GENERATION_FIELDS}, 8)
            need(value.get("generation_policy") == {"max_new_tokens": 8, "full_vocabulary_greedy": True,
                "forced_options": False, "response_cleanup": False}
                 and value["timing"].get("scope") == evaluator.TIMING_SCOPE
                 and value["timing"].get("shared_GPU") is True, "original_raw_QA_and_timing_protocol_required")
            architecture_audit(value)
            units[arm].append(value)
            predictions[arm].append({"decision_id": decision.decision_id, "response": value["raw_response"]})
            hashes[arm].append((filename, sha(path)))
            pair[arm] = value
        a, b = pair["capacity"], pair["protected"]
        need(a["observation"] == b["observation"] and a["encoded_clocks"] == b["encoded_clocks"]
             and a["architecture"]["visual_tokens_per_step"] == b["architecture"]["visual_tokens_per_step"]
             and a["architecture"]["prefix_tokens"] == b["architecture"]["prefix_tokens"]
             and a["generation"]["history_attention"] == b["generation"]["history_attention"],
             "new_paired_observations_clocks_tokens_or_eviction_policy_differ")
        paired.append({"cluster": clusters[decision.video], "task": decision.task,
            "correct": {arm: adapter.exact_raw_score(decision.task, pair[arm]["raw_response"],
                dataset.private_gold[decision.decision_id]) for arm in ARMS},
            "seconds": {arm: pair[arm]["timing"]["warm_request_end_to_end_seconds"] for arm in ARMS}})
    scores = {arm: adapter.score_complete(dataset, predictions[arm]) for arm in ARMS}
    statistics_result = old.paired_statistics(paired, replicates=4000, seed=23)
    statistics_result["mean_request_latency_difference_seconds"]["scope"] = evaluator.TIMING_SCOPE
    for arm in ARMS:
        need(abs(scores[arm]["official_formula_overall_percent"] - statistics_result["point_metrics_percent"][arm]["overall"]) < 1e-9,
             "official_raw_scorer_and_fixed12task_macro_formula_differ")
    return {"schema": "trace-history-channel-trained-official-report-v1", "complete": True,
        "arms": list(ARMS), "decisions_per_arm": 3035, "both_complete_before_quality": True,
        "all_three_categories_and_twelve_tasks_retained": True, "sources": 644, "exact_source_byte_clusters": 642,
        "new_training_protocol": config["protocol"], "training_config_sha256": sha(config_path),
        "source_commit": source_commit, "source_files": sources, "new_architecture_joint_QA_training": True,
        "trained_and_executed_FA_policy": "drop_old_visual", "joint_QA_updates_per_arm": 1024,
        "qualified_unique_TRAIN_examples": config["training"]["qualified_TRAIN_examples"],
        "training_data_receipt_sha256": config["training"]["data_complete_sha256"],
        "original_public_source_protocol_sha256": sha(Path(config["original_stage"]) / "orchestration/protocol.json"),
        "original_public_runtime_protocol_sha256": sha(protocol["_path"]),
        "original_source_bundle_sha256": config["original_stage_bundle_sha256"],
        "original_public_statistics_source_sha256": sha(Path(config["original_stage"]) / "evaluation/score_official.py"),
        "input_manifest_sha256": protocol["official_evaluation"]["input_manifest_sha256"],
        "annotation_sha256": protocol["official_evaluation"]["annotation_sha256"],
        "paired_training_audit_sha256": sha(audit_path), "checkpoints": checkpoints,
        "scores": scores, "paired_statistics": statistics_result,
        "costs": resource_costs(units, old, evaluator.TIMING_SCOPE), "HLD_label_census": old.hld_census(dataset),
        "run_sha256": {arm: sha(folders[arm] / "run.json") for arm in ARMS},
        "raw_prediction_file_hash_manifest_digest": {arm: digest(hashes[arm]) for arm in ARMS},
        "old_checkpoint_or_training_identity_substituted": False, "capacity_matched_gate_parameters": True,
        "capacity_matched_extra_E_Q_compute_or_memory": False,
        "development_exposed_exploratory_unadjusted": True, "untouched_confirmation_claimed": False,
        "official_submission_claimed": False, "persistent_stream_memory_claimed": False,
        "constant_memory_streaming_claimed": False, "novelty_established": False,
        "automatic_model_selection_or_training_expansion": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    report = score(args.config, args.run_root, args.source_commit)
    raw = json.dumps(report, indent=2, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        need(args.out.read_text() == raw, "immutable_complete_new_official_report_changed")
    else:
        temporary = args.out.with_name(args.out.name + ".partial")
        temporary.write_text(raw)
        temporary.replace(args.out)
    print(json.dumps({"complete": True, "decisions_per_arm": 3035, "source_byte_clusters": 642,
                      "report_sha256": sha(args.out)}), flush=True)


if __name__ == "__main__":
    main()
