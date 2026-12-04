"""Complete-only fixed-weight history triad, paired statistics and private cases.

Only stdlib is imported at module load. No model inference or architecture
selection occurs here; benchmark labels enter only after complete coverage.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import statistics
import sys

CATEGORIES = {"backward": ("EPM", "ASI", "HLD"),
              "realtime": ("OCR", "ACR", "ATR", "STU", "FPD", "OJR"),
              "forward": ("REC", "SSR", "CRR")}
TASKS = tuple(task for tasks in CATEGORIES.values() for task in tasks)
LABELS = ("full", "compressed", "recent")
PAIRS = (("full", "compressed"), ("full", "recent"), ("compressed", "recent"))
ADAPTER = Path("/data/yyy/tracevl-official-protocol-prep-20261201-001/source/ovo")
ANNOTATION = Path("/nas-data/vlm/data/OVO_Bench/ovo_bench_new.json")
ADAPTER_SHA = "3a5d0d6a3ec3a74a054873a3983bb94531fe2bc726e7ea27735cc43d1bae266f"
ANNOTATION_SHA = "dc4a90daf26764dc8ab8b228ea4af864ba2ea50c2833ead8c9af6573f78ccf97"
CENSUS = Path("/data/yyy/tracevl-runs/official-ovo-source-qualification-20261201-001")
SOURCE_SNAPSHOT_SHA = "9df94ece5479088f63ab4ffba5bc379bf13f39e0706b2cf64d22835e67bb7958"
TIMING = "warm_request_end_to_end_seconds"


def need(value, code):
    if not value:
        raise ValueError(code)


def percentile(values, probability):
    need(values and 0 <= probability <= 1, "nonempty_percentile_sample_required")
    values = sorted(values)
    index = (len(values) - 1) * probability
    lower, fraction = int(index), index - int(index)
    return values[lower] if fraction == 0 else values[lower] * (1 - fraction) + values[lower + 1] * fraction


def official_metrics(task_totals):
    """Exact fixed-task/category weighting; never weight the 3035 polls equally."""
    need(set(task_totals) == set(TASKS) and all(task_totals[task][1] > 0 for task in TASKS),
         "all_fixed_OVO_tasks_required")
    result = {"task:" + task: 100 * task_totals[task][0] / task_totals[task][1] for task in TASKS}
    for category, tasks in CATEGORIES.items():
        result["category:" + category] = statistics.mean(result["task:" + task] for task in tasks)
    result["overall"] = statistics.mean(result["category:" + category] for category in CATEGORIES)
    return result


def interval_reading(interval, margin=2.):
    lower, upper = interval
    need(math.isfinite(lower) and math.isfinite(upper) and lower <= upper
         and math.isfinite(margin) and margin > 0, "finite_ordered_interval_and_margin_required")
    return {"direction": "positive" if lower > 0 else "negative" if upper < 0 else "unresolved",
            "within_predeclared_practical_margin": lower >= -margin and upper <= margin,
            "margin_pp": margin, "zero_crossing_is_not_equivalence": True,
            "exploratory_not_confirmatory_equivalence_test": True}


def paired_triad(rows, *, replicates=4000, seed=23, margin=2.):
    """Joint paired exact-source bootstrap, retaining cross-task covariance.

    Row schema: cluster/task/correct{full,compressed,recent}/seconds{same}.
    Optional test arguments do not change the frozen main's4000/23 contract.
    """
    need(rows and type(replicates) is int and replicates > 0, "paired_complete_rows_required")
    grouped = {}
    wins = {left + "_minus_" + right: Counter() for left, right in PAIRS}
    for row in rows:
        need(row["task"] in TASKS and set(row["correct"]) == set(LABELS)
             and all(type(row["correct"][name]) is int and row["correct"][name] in (0, 1) for name in LABELS)
             and set(row["seconds"]) == set(LABELS)
             and all(type(row["seconds"][name]) in (int, float) and math.isfinite(row["seconds"][name])
                     and row["seconds"][name] >= 0 for name in LABELS), "finite_complete_triad_row_required")
        cluster = grouped.setdefault(row["cluster"], {"tasks": {}, "seconds": [0., 0., 0.], "count": 0})
        task = cluster["tasks"].setdefault(row["task"], [0, 0, 0, 0])
        for index, name in enumerate(LABELS):
            task[index] += row["correct"][name]
            cluster["seconds"][index] += row["seconds"][name]
        task[3] += 1
        cluster["count"] += 1
        for left, right in PAIRS:
            difference = row["correct"][left] - row["correct"][right]
            wins[left + "_minus_" + right]["wins" if difference > 0 else "losses" if difference < 0 else "ties"] += 1
    clusters = [grouped[key] for key in sorted(grouped)]

    def estimate(multiplicities):
        totals = {task: [0, 0, 0, 0] for task in TASKS}
        seconds, count = [0., 0., 0.], 0
        for index, weight in multiplicities.items():
            cluster = clusters[index]
            count += weight * cluster["count"]
            for arm in range(3):
                seconds[arm] += weight * cluster["seconds"][arm]
            for task, values in cluster["tasks"].items():
                for arm in range(4):
                    totals[task][arm] += weight * values[arm]
        if any(values[3] == 0 for values in totals.values()):
            return None
        metrics = {name: official_metrics({task: (values[index], values[3]) for task, values in totals.items()})
                   for index, name in enumerate(LABELS)}
        return metrics, [value / count for value in seconds]

    point = estimate(dict.fromkeys(range(len(clusters)), 1))
    need(point is not None, "all_tasks_in_complete_triad_required")
    metrics = tuple(point[0]["full"])
    draws = {left + "_minus_" + right: {metric: [] for metric in metrics} for left, right in PAIRS}
    latency = {name: [] for name in draws}
    rng, rejected, accepted = random.Random(seed), 0, 0
    while accepted < replicates:
        need(accepted + rejected < max(100000, replicates * 25), "bounded_complete_task_bootstrap_exhausted")
        value = estimate(Counter(rng.randrange(len(clusters)) for _ in clusters))
        if value is None:
            rejected += 1
            continue
        for left, right in PAIRS:
            key = left + "_minus_" + right
            for metric in metrics:
                draws[key][metric].append(value[0][left][metric] - value[0][right][metric])
            latency[key].append(value[1][LABELS.index(left)] - value[1][LABELS.index(right)])
        accepted += 1
    comparisons = {}
    for left, right in PAIRS:
        key = left + "_minus_" + right
        effects = {}
        for metric in metrics:
            interval = [percentile(draws[key][metric], p) for p in (.025, .975)]
            effects[metric] = {"delta_pp": point[0][left][metric] - point[0][right][metric],
                               "source_cluster95_interval_pp": interval, **interval_reading(interval, margin)}
        comparisons[key] = {"effects": effects, "question_weighted_discordance_counts_not_macro_effect": dict(wins[key]),
            "mean_request_latency_difference_seconds": {
                "delta": point[1][LABELS.index(left)] - point[1][LABELS.index(right)],
                "source_cluster95_interval": [percentile(latency[key], p) for p in (.025, .975)],
                "scope": "Paired request times from warm sequential waves; includes host I/O; not an isolated repeated hardware benchmark"}}
    return {"replicates": replicates, "seed": seed, "exact_source_byte_clusters": len(clusters),
        "rejected_empty_task_resamples": rejected,
        "method": "Joint paired source-byte resampling; fixed12 tasks and3 category means; redraw only undefined empty-task replicates",
        "point_metrics_percent": point[0], "paired_comparisons": comparisons}


def load_population(read, sha):
    path = ADAPTER / "protocol.py"
    need(sha(path) == ADAPTER_SHA and sha(ANNOTATION) == ANNOTATION_SHA, "fixed_official_adapter_and_annotation_required")
    spec = importlib.util.spec_from_file_location("official_history_triad_pinned_protocol", path)
    adapter = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = adapter
    spec.loader.exec_module(adapter)
    dataset = adapter.OVOProtocol(ADAPTER / "upstream").load_pinned_population(ANNOTATION)
    need(len(dataset.decisions) == 3035, "complete_original3035_decisions_required")
    return adapter, dataset


def source_clusters(dataset, read, sha):
    paths = [path for path in (CENSUS / "private/snapshots").glob("*/sources.private.json") if sha(path) == SOURCE_SNAPSHOT_SHA]
    need(len(paths) == 1, "same_complete_source_snapshot_required")
    rows = read(paths[0])["sources"]
    result = {row["source"]: row["source_sha256"] for row in rows}
    need(len(rows) == len(result) == 644 and set(result) == {decision.video for decision in dataset.decisions}
         and len(set(result.values())) == 642, "all644_records_and642_exact_source_byte_clusters_required")
    return result


def coverage(folder, ids):
    expected = {hashlib.sha256(key.encode()).hexdigest() + ".json" for key in ids}
    need(len(ids) == len(set(ids)) == 3035
         and {path.name for path in (folder / "questions").glob("*.json")} == expected,
         "all_three_complete3035_populations_required_before_quality")


def validate_run(run, *, subject, ids, package_sha, protocol_sha, admission_sha, input_sha, baseline_sha):
    need(run.get("subject") == subject and run.get("ids") == ids
         and run.get("package_sha256") == package_sha and run.get("protocol_sha256") == protocol_sha
         and run.get("admission_sha256") == admission_sha and run.get("input_manifest_sha256") == input_sha
         and run.get("baseline_snapshot_sha256") == baseline_sha
         and run.get("id") == hashlib.sha256(json.dumps({key: item for key, item in run.items() if key != "id"},
                                                        sort_keys=True, allow_nan=False).encode()).hexdigest(),
         "source_bound_complete_triad_run_identity_required")


def temporal_annotations(row, decision):
    names = ("ask_time", "clue_time", "start_time", "end_time", "start_times", "end_times", "all_steps", "tutorial")
    fields = {name: row[name] for name in names if name in row}
    poll = row.get("test_info", [])[decision.poll_index] if decision.poll_index is not None else None
    interpretation = ("CRR clue/query timing metadata; not a past-memory supporting interval" if decision.task == "CRR"
        else "REC native activity timing annotations; no poll-specific evidence dependency inferred" if decision.task == "REC"
        else "SSR native tutorial/step temporal metadata; no poll-specific evidence dependency inferred" if decision.task == "SSR"
        else "No supporting-evidence interval schema is admitted for this task")
    return {"annotation_sha256": ANNOTATION_SHA, "parent_index": decision.parent_index,
        "poll_index": decision.poll_index, "native_parent_temporal_fields": fields,
        "native_poll_metadata": poll, "task_interpretation": interpretation,
        "supporting_evidence_intervals": None, "evidence_interval_status": "unknown_manual_semantic_review_required",
        "source_temporal_fields_are_not_encoded_clock_intervals": True,
        "original_source_to_encoded_affine_mapping_assumed": False}


def validate_timing(value):
    timing = value["timing"]
    seconds = timing.get(TIMING)
    need(type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0
         and timing.get("includes_clip_hash_metadata_feature_load_prefix_and_LM_generation") is True
         and timing.get("excludes_model_initialization_and_queue_wait") is True,
         "same_actual_GG_warm_request_timing_scope_required")
    return seconds


def require_full_replay(value, prior):
    need(value.get("generation") == prior.get("generation")
         and value.get("raw_response") == prior.get("raw_response"),
         "full_timed_rerun_generation_must_exactly_match_saved_GF_no_relaxation")


def consumed_read(value, label, dense_counts):
    pairs = value["observation"]["frame_times"]
    count = len(pairs)
    need(2 <= count <= 64 and len(dense_counts) == count, "same_two_to64_acquired_native_blocks_required")
    arch = value["architecture"]
    indices = list(range(count)) if label != "recent" else [count - 2, count - 1]
    expected = dense_counts if label == "full" else [16] * (count - 2) + dense_counts[-2:] if label == "compressed" else dense_counts[-2:]
    need(arch.get("visual_tokens_per_step") == expected and arch.get("visual_tokens_total") == sum(expected)
         and arch.get("observed_blocks") == count and arch.get("observed_frame_count") == 2 * count
         and arch.get("prefix_frame_count") == 2 * len(indices), "same_weights_and_actual_consumed_token_geometry_required")
    if label == "compressed":
        need(arch.get("native_prefix") == "all" and arch.get("mode") == "grid"
             and arch.get("recent_dense_steps") == 2, "exact_completed_grid_grid_geometry_required")
    else:
        history = value["history_read"]
        times = [pairs[index] for index in indices]
        timestamps = [value["observation"]["timestamp_text_seconds"][index] for index in indices]
        need(history.get("arm") == ("full" if label == "full" else "recent")
             and history.get("acquired_sampled_blocks") == count and history.get("acquired_sampled_frames") == 2 * count
             and history.get("lm_consumed_block_indices") == indices and history.get("lm_consumed_frame_count") == 2 * len(indices)
             and history.get("lm_consumed_frame_times") == times
             and history.get("lm_consumed_timestamp_text_seconds") == timestamps
             and history.get("lm_consumed_visual_tokens") == sum(expected)
             and history.get("original_sampled_observation_retained") is True
             and arch.get("observed_frame_times") == [time for pair in pairs for time in pair]
             and arch.get("lm_prefix_frame_times") == [time for pair in times for time in pair]
             and arch.get("lm_prefix_step_ends") == [pair[-1] for pair in times]
             and arch.get("timestamp_text_seconds") == timestamps
             and arch.get("native_prefix") == ("all" if label == "full" else "recent")
             and arch.get("mode") == "full" and arch.get("recent_dense_steps") == (0 if label == "full" else 2),
             "explicit_original_clock_and_consumed_history_proof_required")
    return {"acquired_sampled_blocks": count, "acquired_sampled_frames": 2 * count,
        "lm_consumed_block_indices": indices, "lm_consumed_frame_times": [pairs[index] for index in indices],
        "lm_consumed_frame_count": 2 * len(indices), "visual_tokens_per_consumed_block": expected,
        "lm_consumed_visual_tokens": sum(expected), "actual_prefix_tokens": arch["prefix_tokens"],
        "native_position_policy": value.get("history_read", {}).get("native_position_policy", "unchanged-full-native-MRoPE-with-grid-bin-centres")}


def summarize_cost(values):
    result = {}
    for key in ("prefix_tokens", "visual_tokens_total", "observed_frame_count", "prefix_frame_count"):
        samples = [value["architecture"][key] for value in values]
        need(all(type(item) is int and item > 0 for item in samples), "finite_actual_token_frame_counts_required")
        result[key] = {"min": min(samples), "mean": statistics.mean(samples), "max": max(samples)}
    times = [validate_timing(value) for value in values]
    result["warm_request_timing"] = {"requests": len(times), "hits": len(times), "writes": 0,
        "mean_seconds": statistics.mean(times), "p50_seconds": percentile(times, .5),
        "p95_seconds": percentile(times, .95), "sum_worker_request_seconds": sum(times),
        "scope": "Identical GG synchronized request scope: clip hashes/metadata/warm feature load/prefix/LM generation; excludes initialization/queue and prior descriptor precheck"}
    return result


def main():
    from triad_common import (GRID_PARAMETER_SHA, INPUT_MANIFEST_SHA, OLD_OUT, authenticate,
                              frozen_modules, read, sha, write_new)
    from controller import validate_admission, validate_snapshot
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "protocol", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    protocol, package_sha = authenticate(args.protocol)
    protocol_sha = sha(args.protocol)
    baseline_path = args.root / "private/baseline-hashes.json"
    baseline = read(baseline_path)
    validate_snapshot(baseline)
    manifest = read(protocol["input_manifest"])
    need(sha(protocol["input_manifest"]) == INPUT_MANIFEST_SHA and manifest.get("complete") is True,
         "same_complete3035_input_manifest_required")
    ids = [entry["decision_id"] for entry in manifest["descriptors"]]
    descriptors = {entry["decision_id"]: entry for entry in manifest["descriptors"]}
    folders = {"full": args.root / "grid_full_timed", "compressed": Path(protocol["gg_root"]) / "grid_grid",
               "recent": args.root / "grid_recent"}
    runs = {}
    # Complete filename/run metadata of all three populations precedes raw
    # prediction/label reads and every new quality calculation.
    for label, folder in folders.items():
        coverage(folder, ids)
        runs[label] = read(folder / "run.json")
    for arm, label in (("full", "full"), ("recent", "recent")):
        admission_path = args.root / "TRAIN-admission" / arm / "admission-receipt.json"
        validate_admission(read(admission_path), package_sha, protocol_sha, arm)
        validate_run(runs[label], subject=folders[label].name, ids=ids, package_sha=package_sha,
            protocol_sha=protocol_sha, admission_sha=sha(admission_path), input_sha=INPUT_MANIFEST_SHA,
            baseline_sha=sha(baseline_path))
    need(sha(folders["compressed"] / "run.json") == baseline["GG"]["run_sha256"], "same_completed_GG_run_required")
    if args.out.exists():
        previous = read(args.out)
        need(previous.get("complete") is True and previous.get("package_sha256") == package_sha
             and previous.get("protocol_sha256") == protocol_sha, "existing_triad_report_identity_changed")
        return
    adapter, dataset = load_population(read, sha)
    need([decision.decision_id for decision in dataset.decisions] == ids, "same_original_ordered_decision_population_required")
    sources = source_clusters(dataset, read, sha)
    frozen = frozen_modules()
    predictions, units = {name: [] for name in LABELS}, {name: [] for name in LABELS}
    paired_rows, question_rows, review_rows = [], [], []
    old_GF = OLD_OUT / "grid_full"
    old_run = read(old_GF / "run.json")
    for decision in dataset.decisions:
        key = decision.decision_id
        filename = hashlib.sha256(key.encode()).hexdigest() + ".json"
        values = {label: read(folder / "questions" / filename) for label, folder in folders.items()}
        prior = read(old_GF / "questions" / filename)
        need(prior.get("run") == old_run["id"], "saved_GF_raw_run_identity_differs")
        require_full_replay(values["full"], prior)
        observation = (prior["observation"], prior["encoded_clocks"])
        dense_counts = prior["architecture"]["visual_tokens_per_step"]
        correct, seconds, reads = {}, {}, {}
        for label in LABELS:
            value = values[label]
            need(value.get("run") == runs[label]["id"] and value.get("request_id") == key
                 and value.get("descriptor_sha256") == descriptors[key]["sha256"]
                 and value.get("raw_response") == value["generation"]["response"]
                 and (value["observation"], value["encoded_clocks"]) == observation
                 and value["checkpoint_runtime"]["checkpoint"]["adapter_sha256"] == GRID_PARAMETER_SHA
                 and value.get("feature_cache", {}).get("hit") == 1 and value["feature_cache"].get("write") == 0
                 and value.get("role") == "short" and value.get("engineering_only") is False
                 and value.get("generation_policy") == {"max_new_tokens": 8, "full_vocabulary_greedy": True,
                                                        "forced_options": False, "response_cleanup": False},
                 "same_grid256_weights_observations_raw_prompt_and_warm_cache_required")
            frozen["common"].validate_generation(value["generation"], 8)
            if label != "compressed":
                proof = value["checkpoint_runtime"]["history_triad_control"]
                need(proof.get("arm") == ("full" if label == "full" else "recent")
                     and proof.get("package_sha256") == package_sha and proof.get("protocol_sha256") == protocol_sha
                     and proof.get("grid_LoRA_sha256") == GRID_PARAMETER_SHA and proof.get("loaded_LoRA_unchanged") is True,
                     "new_triad_runtime_weight_and_source_proof_required")
            correct[label] = adapter.exact_raw_score(decision.task, value["raw_response"], dataset.private_gold[key])
            seconds[label] = validate_timing(value)
            reads[label] = consumed_read(value, label, dense_counts)
            predictions[label].append({"decision_id": key, "response": value["raw_response"]})
            units[label].append(value)
        reasons = []
        contrasts = {}
        for left, right in PAIRS:
            difference = correct[left] - correct[right]
            name = left + "_minus_" + right
            contrasts[name] = "left_only_correct" if difference > 0 else "right_only_correct" if difference < 0 else "both_correct" if correct[left] else "both_wrong"
            if difference:
                reasons.append(name + ":" + contrasts[name])
        paired_rows.append({"cluster": sources[decision.video], "task": decision.task, "correct": correct, "seconds": seconds})
        table = {"decision_id": key, "parent_id": decision.parent_id, "parent_index": decision.parent_index,
            "poll_index": decision.poll_index, "video": decision.video, "source_byte_sha256": sources[decision.video],
            "task": decision.task, "official_category": decision.category,
            "task_proxy": "historical-task-proxy" if decision.task in CATEGORIES["backward"]
                else "current-perception-task-proxy" if decision.task in CATEGORIES["realtime"] else "forward-task-separate",
            "task_proxy_is_not_proven_question_level_evidence_dependency": True,
            "public_prompt_private_review_only": decision.prompt, "gold_private_review_only": dataset.private_gold[key],
            "correct": correct, "raw_responses": {name: values[name]["raw_response"] for name in LABELS},
            "generation_stop_metadata": {name: values[name]["generation"] for name in LABELS},
            "paired_correctness_patterns": contrasts, "acquired_observation": values["full"]["observation"],
            "consumed_readout": reads, "encoded_clocks": values["full"]["encoded_clocks"],
            "candidate_input_losses_not_verified_supporting_evidence": {
                "compressed": {"all_sampled_blocks_retained": True, "historical_spatial_pool_grid": [4, 4],
                    "historical_spatial_detail_pooled_in_blocks": list(range(len(dense_counts) - 2)),
                    "original_historical_visual_tokens_per_block": dense_counts[:-2], "pooled_tokens_per_block": 16},
                "recent": {"removed_historical_blocks": [{"block_index": index,
                    "encoded_frame_times": values["full"]["observation"]["frame_times"][index],
                    "native_timestamp_text_seconds": values["full"]["observation"]["timestamp_text_seconds"][index]}
                    for index in range(len(dense_counts) - 2)]}},
            "warm_request_end_to_end_seconds": seconds,
            "native_annotation_temporal_metadata": temporal_annotations(dataset.private_original_rows[decision.parent_index], decision),
            "manual_evidence_review": {"status": "unknown", "old_evidence_interval": None,
                "local_detail_required": None, "evidence_visible_in_recent": None, "review_notes": None},
            "evidence_loss_causality_claimed": False, "manual_supporting_evidence_review_required": True}
        question_rows.append(table)
        if reasons:
            review_rows.append({**table, "selection_reasons": reasons, "selection_is_posthoc_error_analysis": True,
                                "oracle_model_input_authorized_or_created": False})
    scores = {name: adapter.score_complete(dataset, value) for name, value in predictions.items()}
    old_score = read(OLD_OUT / "complete-score.json")
    gg_score = read(Path(protocol["gg_root"]) / "final-report.json")
    need(scores["full"] == old_score["subjects"]["grid_full"]
         and scores["compressed"] == gg_score["scores"]["grid_grid"], "unchanged_pinned_raw_scorer_must_replay_saved_full_and_GG")
    analysis = paired_triad(paired_rows, replicates=4000, seed=23,
                            margin=protocol["analysis"]["practical_equivalence_margin_pp"])
    private_table = args.root / "private/per-question-evidence-table.json"
    review_queue = args.root / "private/manual-evidence-review-queue.json"
    write_new(private_table, {"complete": True, "decisions": 3035, "private": True, "rows": question_rows})
    write_new(review_queue, {"complete_population_precedes_selection": True, "private": True,
        "supporting_evidence_intervals_not_invented": True, "manual_review_only_no_oracle_inference": True,
        "both_directions_of_every_pair_retained": True,
        "selection_reason_counts": dict(Counter(reason for row in review_rows for reason in row["selection_reasons"])),
        "rows": review_rows})
    validate_snapshot(baseline)
    result = {"complete": True, "all_three_complete_before_quality": True,
        "decisions_per_arm": 3035, "sources": 644, "exact_source_byte_clusters": 642,
        "all_644_source_records_retained_including_two_former_holds": True,
        "package_sha256": package_sha, "protocol_sha256": protocol_sha, "input_manifest_sha256": INPUT_MANIFEST_SHA,
        "baseline_snapshot_sha256": sha(baseline_path), "all_old9105_and_GG3035_files_unchanged": True,
        "full_timed_raw_generation_exact_saved_GF": True, "full_timed_first_all_vocab_logits_replay_claimed": False,
        "subject_aliases": {"full": "grid_full_timed", "compressed": "grid_grid", "recent": "grid_recent"},
        "scores": scores, "paired_statistics": analysis,
        "actual_tokens_frames_and_same_scope_warm_timing": {name: summarize_cost(value) for name, value in units.items()},
        "task_proxy_groups": {"historical": list(CATEGORIES["backward"]), "current_perception": list(CATEGORIES["realtime"]),
                              "forward_separate": list(CATEGORIES["forward"]), "question_level_dependency_proven": False},
        "per_question_private_table": {"path": str(private_table), "sha256": sha(private_table), "rows": 3035},
        "manual_evidence_review_queue": {"path": str(review_queue), "sha256": sha(review_queue), "rows": len(review_rows)},
        "supporting_evidence_interval_semantics": "Unknown; native temporal annotations preserved privately with task/provenance; no source-to-encoded affine map or evidence interval inferred",
        "recent_position_scope": "Last2 of original sampled blocks; original timestamp text with compact native M-RoPE after wrapper removal; not a1fps SimpleStream reproduction or pure value-only intervention",
        "exploratory_unadjusted": True, "supplemental_selected_after_prior_scores_seen": True,
        "automatic_architecture_selection": False, "automatic_oracle_or_gold_model_input": False,
        "new_training_or_memory_architecture_claim": False, "official_submission_claimed": False,
        "interpretation": "Use paired source-video intervals and actual cases to decide next model work. Zero-crossing alone is unresolved, not equivalence; manual supporting-evidence/oracle design remains a separate conditional stage."}
    write_new(args.out, result)
    print(json.dumps({"complete": True, "decisions_per_arm": 3035, "report_sha256": sha(args.out)}))


if __name__ == "__main__":
    main()
