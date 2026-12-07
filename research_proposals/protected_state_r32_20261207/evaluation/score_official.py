"""Complete-only paired public QA scoring for the two new trained operators."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import random
import re
import statistics

from evaluate_official import (ARMS, POLICY, TIMING_SCOPE, authenticate, checkpoint_metadata,
    descriptors, digest, frozen_modules, need, population, read, require_smoke,
    run_identity, sha, validate_unit, write_new)

CATEGORIES = {"backward": ("EPM", "ASI", "HLD"),
              "realtime": ("OCR", "ACR", "ATR", "STU", "FPD", "OJR"),
              "forward": ("REC", "SSR", "CRR")}
TASKS = tuple(task for names in CATEGORIES.values() for task in names)


def percentile(values, probability):
    need(values and 0 <= probability <= 1, "nonempty_percentile_sample_required")
    values = sorted(values)
    index = (len(values) - 1) * probability
    lo, fraction = int(index), index - int(index)
    return values[lo] if fraction == 0 else values[lo] * (1 - fraction) + values[lo + 1] * fraction


def macro_metrics(totals):
    need(set(totals) == set(TASKS) and all(totals[task][1] > 0 for task in TASKS),
         "all_fixed_public_tasks_required")
    result = {"task:" + task: 100 * totals[task][0] / totals[task][1] for task in TASKS}
    for category, tasks in CATEGORIES.items():
        result["category:" + category] = statistics.mean(result["task:" + task] for task in tasks)
    result["overall"] = statistics.mean(result["category:" + category] for category in CATEGORIES)
    return result


def paired_statistics(rows, *, replicates=4000, seed=23):
    """Joint exact-source-byte cluster draws; every fixed task remains weighted."""
    need(rows and type(replicates) is int and replicates > 0, "complete_paired_rows_required")
    grouped, discordance = {}, Counter()
    for row in rows:
        need(row["task"] in TASKS and set(row["correct"]) == set(ARMS)
             and all(type(row["correct"][arm]) is int and row["correct"][arm] in (0, 1) for arm in ARMS)
             and set(row["seconds"]) == set(ARMS)
             and all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in row["seconds"].values()),
             "finite_complete_paired_official_rows_required")
        group = grouped.setdefault(row["cluster"], {"tasks": {}, "seconds": [0., 0.], "count": 0})
        task = group["tasks"].setdefault(row["task"], [0, 0, 0])
        for i, arm in enumerate(ARMS):
            task[i] += row["correct"][arm]
            group["seconds"][i] += row["seconds"][arm]
        task[2] += 1
        group["count"] += 1
        delta = row["correct"]["protected"] - row["correct"]["capacity"]
        discordance["protected_only_correct" if delta > 0 else "capacity_only_correct" if delta < 0 else "tied"] += 1
    groups = [grouped[key] for key in sorted(grouped)]

    def estimate(multiplicities):
        totals, seconds, count = {task: [0, 0, 0] for task in TASKS}, [0., 0.], 0
        for index, weight in multiplicities.items():
            group = groups[index]
            count += weight * group["count"]
            for i in range(2):
                seconds[i] += weight * group["seconds"][i]
            for task, values in group["tasks"].items():
                for i in range(3):
                    totals[task][i] += weight * values[i]
        if any(values[2] == 0 for values in totals.values()):
            return None
        metrics = {arm: macro_metrics({task: (values[i], values[2]) for task, values in totals.items()})
                   for i, arm in enumerate(ARMS)}
        return metrics, [value / count for value in seconds]

    point = estimate(dict.fromkeys(range(len(groups)), 1))
    need(point is not None, "complete_population_must_contain_all_tasks")
    samples = {key: [] for key in point[0]["capacity"]}
    latency, rng, accepted, rejected = [], random.Random(seed), 0, 0
    while accepted < replicates:
        need(accepted + rejected < max(100000, replicates * 25), "bounded_paired_bootstrap_exhausted")
        value = estimate(Counter(rng.randrange(len(groups)) for _ in groups))
        if value is None:
            rejected += 1
            continue
        for key in samples:
            samples[key].append(value[0]["protected"][key] - value[0]["capacity"][key])
        latency.append(value[1][1] - value[1][0])
        accepted += 1
    effects = {}
    for key, draws in samples.items():
        interval = [percentile(draws, p) for p in (.025, .975)]
        effects[key] = {"delta_pp": point[0]["protected"][key] - point[0]["capacity"][key],
            "source_cluster95_interval_pp": interval,
            "direction": "positive" if interval[0] > 0 else "negative" if interval[1] < 0 else "unresolved",
            "zero_crossing_is_not_equivalence": True}
    return {"contrast": "protected_minus_capacity", "replicates": replicates, "seed": seed,
        "exact_source_byte_clusters": len(groups), "rejected_empty_task_resamples": rejected,
        "method": "Joint paired source-byte cluster resampling; fixed12task/3category weighting; redraw only undefined empty-task draws",
        "point_metrics_percent": point[0], "effects": effects,
        "question_weighted_discordance_not_macro_effect": dict(discordance),
        "mean_request_latency_difference_seconds": {"delta": point[1][1] - point[1][0],
            "source_cluster95_interval": [percentile(latency, p) for p in (.025, .975)],
            "shared_GPU": True, "dedicated_hardware_benchmark": False, "scope": TIMING_SCOPE}}


def source_clusters(dataset, mapping):
    result = {}
    for decision in dataset.decisions:
        descriptor = read(mapping[decision.decision_id]["path"])
        artifact = descriptor["artifacts"]["receipt"]
        need(sha(artifact["path"]) == artifact["sha256"], "source_clock_receipt_changed")
        source = read(artifact["path"])["source_sha256"]
        need(isinstance(source, str) and re.fullmatch(r"[0-9a-f]{64}", source),
             "actual_original_source_byte_sha_required")
        prior = result.setdefault(decision.video, source)
        need(prior == source, "one_source_record_has_conflicting_original_bytes")
    need(len(result) == 644 and len(set(result.values())) == 642,
         "all644_source_records_and642_exact_byte_clusters_required")
    return result


def complete_coverage(folder, ids):
    expected = {hashlib.sha256(value.encode()).hexdigest() + ".json" for value in ids}
    need(len(ids) == len(set(ids)) == 3035
         and {p.name for p in (folder / "questions").glob("*.json")} == expected,
         "both_complete3035_populations_required_before_any_quality")


def costs(values):
    result = {}
    for arm in ARMS:
        units = values[arm]
        seconds = [unit["timing"]["warm_request_end_to_end_seconds"] for unit in units]
        measurements = {}
        for name in ("prefix_tokens", "visual_tokens_total", "observed_frame_count", "prefix_frame_count"):
            counts = [unit["architecture"][name] for unit in units]
            measurements[name] = {"min": min(counts), "mean": statistics.mean(counts), "max": max(counts)}
        result[arm] = {**measurements, "requests": len(units), "cache_hits": len(units), "cache_writes": 0,
            "mean_seconds": statistics.mean(seconds), "p50_seconds": percentile(seconds, .5),
            "p95_seconds": percentile(seconds, .95), "sum_worker_request_seconds": sum(seconds),
            "scope": TIMING_SCOPE, "shared_GPU": True, "dedicated_hardware_benchmark": False,
            "memory_cap_GiB": 39, "new_visual_tokens": 0,
            "canonical_feature_preparation_seconds": sum(unit.get("canonical_feature_preparation", {}).get("seconds", 0) for unit in units),
            "canonical_feature_preparation_writes": sum(unit.get("canonical_feature_preparation", {}).get("write", 0) for unit in units),
            "canonical_feature_preparation_hits": sum(unit.get("canonical_feature_preparation", {}).get("hit", 0) for unit in units)}
    return result


def hld_census(dataset):
    rows = [dataset.private_original_rows[d.parent_index] for d in dataset.decisions if d.task == "HLD"]
    correct_options = [row["options"][row["gt"]] for row in rows]
    normalized = [" ".join(re.sub(r"[^a-z0-9 ]", " ", value.lower()).split()) for value in correct_options]
    need(len(rows) == 186 and set(normalized) == {"unable to answer"}, "pinned_HLD_abstention_label_census_changed")
    return {"decisions": 186, "all_gold_options_normalize_to_unable_to_answer": True,
            "interpretation": "HLD correctness measures correct abstention here, not localized historical detail recovery",
            "no_task_or_decision_removed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol, package_sha = authenticate(args.protocol)
    protocol["_path"] = str(args.protocol)
    frozen = frozen_modules(protocol)
    adapter, dataset = population(protocol, frozen)
    ids = [decision.decision_id for decision in dataset.decisions]
    folders = {arm: args.root / "official" / arm for arm in ARMS}
    # No labels are scored, correctness inspected or summary emitted until BOTH
    # exact full populations are present. This is a single final paired read.
    for folder in folders.values():
        complete_coverage(folder, ids)
    mapping = descriptors(protocol, dataset.decisions, frozen)
    sources = source_clusters(dataset, mapping)
    training_audit_path = args.root / "paired-training-audit.json"
    training_audit = read(training_audit_path)
    need(training_audit.get("complete") is True and training_audit.get("passed") is True
         and training_audit.get("target_update") == protocol["training"]["updates"]
         and training_audit.get("same_complete_schedule") is True
         and training_audit.get("same_actual_ID_order") is True
         and training_audit.get("new_optimizers") is True
         and set(training_audit.get("arms", {})) == set(ARMS),
         "complete_matched_paired_joint_QA_training_audit_required")
    runs, checkpoints = {}, {}
    for arm in ARMS:
        checkpoint = args.root / "train" / arm / ("checkpoint-%06d" % protocol["training"]["updates"])
        training, receipt = checkpoint_metadata(checkpoint, arm, protocol)
        admitted = training_audit["arms"][arm]
        need(admitted.get("complete_sha256") == sha(checkpoint / "complete.json")
             and admitted.get("run_id") == training["id"]
             and admitted.get("parameter_sha256") == receipt["adapter_sha256"]
             and admitted.get("update") == protocol["training"]["updates"], "paired_training_audit_checkpoint_binding_differs")
        expected = run_identity(protocol, package_sha, checkpoint, arm, dataset,
                                require_smoke(protocol, arm, checkpoint))
        runs[arm] = read(folders[arm] / "run.json")
        need(runs[arm] == expected and runs[arm]["policy"] == POLICY, "complete_operator_run_provenance_differs")
        checkpoints[arm] = {"training_run": training["id"], "complete_sha256": sha(checkpoint / "complete.json"),
            "parameter_sha256": receipt["adapter_sha256"], "parameter_groups": receipt["parameter_groups"]}
    units, predictions, paired = {arm: [] for arm in ARMS}, {arm: [] for arm in ARMS}, []
    raw_hashes = {arm: {} for arm in ARMS}
    for decision in dataset.decisions:
        filename = hashlib.sha256(decision.decision_id.encode()).hexdigest() + ".json"
        pair = {}
        for arm in ARMS:
            path = folders[arm] / "questions" / filename
            value = read(path)
            validate_unit(value, runs[arm], decision, mapping[decision.decision_id]["sha256"])
            frozen["common"].validate_generation(value["generation"], 8)
            need(value["generation_policy"] == {"max_new_tokens": 8, "full_vocabulary_greedy": True,
                "forced_options": False, "response_cleanup": False}
                and value["timing"].get("scope") == TIMING_SCOPE
                and value["timing"].get("shared_GPU") is True, "paired_raw_generation_or_timing_scope_changed")
            units[arm].append(value)
            predictions[arm].append({"decision_id": decision.decision_id, "response": value["raw_response"]})
            raw_hashes[arm][filename] = sha(path)
            pair[arm] = value
        need(pair["capacity"]["observation"] == pair["protected"]["observation"]
             and pair["capacity"]["encoded_clocks"] == pair["protected"]["encoded_clocks"]
             and pair["capacity"]["architecture"]["visual_tokens_per_step"] ==
                 pair["protected"]["architecture"]["visual_tokens_per_step"]
             and pair["capacity"]["architecture"]["prefix_tokens"] == pair["protected"]["architecture"]["prefix_tokens"],
             "paired_operator_observations_clocks_or_token_budget_differ")
        paired.append({"cluster": sources[decision.video], "task": decision.task,
            "correct": {arm: adapter.exact_raw_score(decision.task, pair[arm]["raw_response"],
                         dataset.private_gold[decision.decision_id]) for arm in ARMS},
            "seconds": {arm: pair[arm]["timing"]["warm_request_end_to_end_seconds"] for arm in ARMS}})
    analysis = protocol["evaluation"]["analysis"]
    need(analysis["bootstrap_draws"] == 4000 and analysis["seed"] == 23, "frozen_paired_analysis_required")
    scores = {arm: adapter.score_complete(dataset, predictions[arm]) for arm in ARMS}
    statistics_result = paired_statistics(paired, replicates=4000, seed=23)
    for arm in ARMS:
        need(abs(scores[arm]["official_formula_overall_percent"] -
            statistics_result["point_metrics_percent"][arm]["overall"]) < 1e-9,
            "pinned_scorer_and_paired_macro_formula_differ")
    report = {"complete": True, "arms": list(ARMS), "decisions_per_arm": 3035,
        "both_complete_before_quality": True, "all_three_categories_and_twelve_tasks_retained": True,
        "sources": 644, "exact_source_byte_clusters": 642, "package_sha256": package_sha,
        "protocol_sha256": sha(args.protocol),
        "joint_QA_updates_per_arm": protocol["training"]["updates"],
        "qualified_unique_TRAIN_examples": protocol["training"]["qualified_TRAIN_examples"],
        "training_data_receipt_sha256": protocol["training"]["data_complete_sha256"],
        "input_manifest_sha256": protocol["official_evaluation"]["input_manifest_sha256"],
        "annotation_sha256": protocol["official_evaluation"]["annotation_sha256"],
        "paired_training_audit_sha256": sha(training_audit_path),
        "checkpoints": checkpoints, "scores": scores, "paired_statistics": statistics_result,
        "costs": costs(units), "HLD_label_census": hld_census(dataset),
        "run_sha256": {arm: sha(folders[arm] / "run.json") for arm in ARMS},
        "raw_prediction_file_hash_manifest_digest": {arm: digest(raw_hashes[arm]) for arm in ARMS},
        "new_architecture_joint_QA_training": True, "capacity_matched_gate_parameters": True,
        "capacity_matched_extra_E_Q_compute_or_memory": False,
        "development_exposed_exploratory_unadjusted": True, "untouched_confirmation_claimed": False,
        "official_submission_claimed": False, "persistent_stream_memory_claimed": False,
        "old_local_detail_recovery_claimed": False, "novelty_established": False,
        "automatic_model_selection_or_training_expansion": False}
    write_new(args.out, report)


if __name__ == "__main__":
    main()
