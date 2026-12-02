"""Final-only exploratory paired analysis after all six full populations."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics

from contract import (CONFIGURATIONS, DATASETS, authenticate_package, complete_populations, read,
                      require, sha, validate_data, validate_generation, validate_geometry, write)

REALTIME = {"OCR", "ACR", "ATR", "STU", "FPD", "OJR"}
CONTRASTS = (("full_full", "grid_full"), ("full_full", "grid_grid"), ("grid_full", "grid_grid"))


def percentile(values, probability):
    values = sorted(values)
    index = (len(values) - 1) * probability
    low, fraction = int(index), index - int(index)
    return values[low] if not fraction else values[low] * (1 - fraction) + values[low + 1] * fraction


def paired(left, right):
    require(left and len(left) == len(right), "nonempty_equal_paired_population_required")
    groups = defaultdict(lambda: [0., 0., 0])
    for a, b in zip(left, right, strict=True):
        require(a["id"] == b["id"] and a["source"] == b["source"], "paired_source_IDs_differ")
        value = groups[a["source"]]
        value[0] += a["nll"] - b["nll"]
        value[1] += a["correct"] - b["correct"]
        value[2] += 1
    values = [groups[key] for key in sorted(groups)]
    n = sum(value[2] for value in values)
    rng, samples = random.Random(23), [[], []]
    for _ in range(4000):
        chosen = [values[rng.randrange(len(values))] for _ in values]
        count = sum(value[2] for value in chosen)
        for index in (0, 1):
            samples[index].append(sum(value[index] for value in chosen) / count)
    return {"questions": n, "source_clusters": len(values), "bootstrap_draws": 4000, "seed": 23,
        "weighting": "question mean; resample paired source clusters",
        "NLL_full_configuration_minus_control": {"delta": sum(value[0] for value in values) / n,
            "ci95": [percentile(samples[0], p) for p in (.025, .975)]},
        "accuracy_pp_full_configuration_minus_control": {"delta": 100 * sum(value[1] for value in values) / n,
            "ci95": [100 * percentile(samples[1], p) for p in (.025, .975)]}}


def summary(values):
    return {"questions": len(values), "source_clusters": len({value["source"] for value in values}),
            "strict_accuracy_percent": 100 * statistics.mean(value["correct"] for value in values),
            "option_normalized_gold_NLL": statistics.mean(value["nll"] for value in values)}


def paired_task_macro(left, right):
    """Joint source resampling preserves cross-task covariance."""
    groups = defaultdict(dict)
    tasks = sorted({row["task"] for row in left})
    require(tasks and len(left) == len(right), "nonempty_task_macro_pair_required")
    for a, b in zip(left, right, strict=True):
        require((a["id"], a["source"], a["task"]) == (b["id"], b["source"], b["task"]),
                "task_macro_paired_population_differs")
        value = groups[a["source"]].setdefault(a["task"], [0., 0., 0])
        value[0] += a["nll"] - b["nll"]
        value[1] += a["correct"] - b["correct"]
        value[2] += 1
    sources = [groups[key] for key in sorted(groups)]

    def means(chosen):
        sums = {task: [0., 0., 0] for task in tasks}
        for source in chosen:
            for task, value in source.items():
                for index in range(3):
                    sums[task][index] += value[index]
        if any(value[2] == 0 for value in sums.values()):
            return None
        return [statistics.mean(value[index] / value[2] for value in sums.values()) for index in (0, 1)]

    point = means(sources)
    rng, samples, rejected = random.Random(23), [[], []], 0
    while len(samples[0]) < 4000:
        require(len(samples[0]) + rejected < 100000, "insufficient_complete_task_macro_bootstrap_draws")
        value = means([sources[rng.randrange(len(sources))] for _ in sources])
        if value is None:
            rejected += 1
            continue
        for index in (0, 1):
            samples[index].append(value[index])
    return {"questions": len(left), "source_clusters": len(sources), "task_count": len(tasks),
        "bootstrap_draws": 4000, "seed": 23, "draws_missing_any_fixed_task_redrawn": rejected,
        "weighting": "equal fixed-task macro; joint paired source-cluster resampling; redraw undefined empty-task replicates",
        "NLL_left_minus_right": {"delta": point[0], "ci95": [percentile(samples[0], p) for p in (.025, .975)]},
        "accuracy_pp_left_minus_right": {"delta": 100 * point[1],
            "ci95": [100 * percentile(samples[1], p) for p in (.025, .975)]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "root", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    _package, protocol, package_sha = authenticate_package(args.protocol)
    require(not args.out.exists(), "fresh_final_report_required")
    runs = complete_populations(args.root, args.protocol)
    # All six identities and exact filename sets pass before any scores open.
    per_dataset, artifacts = {}, {}
    for dataset in DATASETS:
        manifest, _media, _data, _identity = validate_data(protocol, dataset)
        rows = {row["id"]: row for row in (json.loads(line) for line in manifest.read_text().splitlines() if line.strip())}
        metrics, observations, per_config = {}, {}, {}
        artifacts[dataset] = {}
        for name, (arm, read_mode) in CONFIGURATIONS.items():
            folder, run = args.root / "eval" / dataset / name, runs[dataset][name]
            values, predictions = [], []
            for key in run["ids"]:
                row = rows[key]
                item = read(folder / "questions" / (hashlib.sha256(key.encode()).hexdigest() + ".json"))
                require(item.get("run") == run["id"] and item.get("id") == key and item.get("video") == row["video"]
                        and item.get("arm") == arm and item.get("read_mode") == read_mode
                        and item.get("configuration") == name and item.get("dataset") == dataset,
                        "final_unit_identity_differs")
                validate_geometry(item["architecture"], read_mode, exact_cap=dataset == "nextqa")
                validate_generation(item["generation"])
                require(item.get("trained_architecture") == run["trained_architecture"]
                        and item.get("inference_geometry_migration") is (arm != read_mode)
                        and item.get("loaded_parameters", {}).get("exact_checkpoint_copy") is True
                        and item["loaded_parameters"].get("parameter_sha256") == run["checkpoint"]["adapter_sha256"]
                        and all(item["inference_architecture"].get(k) == v
                                for k, v in run["inference_geometry"].items()), "final_checkpoint_geometry_proof_differs")
                logits, gold = item["option_logits"], row["answer"]
                require(type(gold) is int and len(logits) == len(row["options"]) and 0 <= gold < len(logits)
                        and all(type(value) in (int, float) and math.isfinite(value) for value in logits), "invalid_final_option_logits")
                peak = max(logits)
                nll = math.log(math.fsum(math.exp(value - peak) for value in logits)) + peak - logits[gold]
                match = re.fullmatch(r"\s*([A-Z])[.)]?\s*", item["answer"])
                correct = bool(match and ord(match[1]) - 65 == gold)
                require(item.get("correct") is correct and item["generation"]["response"] == item["answer"]
                        and item["generation"]["token_ids"] == item["token_ids"]
                        and math.isclose(item["gold_option_nll"], nll, rel_tol=1e-6, abs_tol=1e-6),
                        "final_scores_do_not_reproduce_from_raw_output")
                values.append({"id": key, "source": row.get("source_group") or row["video"], "task": row.get("task"),
                               "nll": nll, "correct": int(correct)})
                predictions.append(item)
            metrics[name], observations[name] = values, predictions
            costs = {key: {"min": min(item["architecture"][key] for item in predictions),
                "mean": statistics.mean(item["architecture"][key] for item in predictions),
                "max": max(item["architecture"][key] for item in predictions)}
                for key in ("prefix_tokens", "visual_tokens_total", "observed_dense_visual_tokens", "actual_frame_count")}
            per_config[name] = {**summary(values), "checkpoint_training_arm": arm, "inference_mode": read_mode,
                "actual_budget": costs, "mean_LM_generation_seconds": statistics.mean(item["timing"]["generation_seconds"] for item in predictions),
                "mean_end_to_end_seconds": statistics.mean(item["timing"]["total_seconds"] for item in predictions),
                "peak_allocated_bytes": max(item["memory"]["peak_allocated_bytes"] for item in predictions),
                "peak_reserved_bytes": max(item["memory"]["peak_reserved_bytes"] for item in predictions),
                "per_task": {str(task): summary([value for value in values if value["task"] == task])
                             for task in sorted({value["task"] for value in values}, key=str)}}
            path = folder / "predictions.jsonl"
            content = "".join(json.dumps(item, allow_nan=False) + "\n" for item in predictions)
            require(not path.exists() or path.read_text() == content, "existing_final_predictions_changed")
            path.write_text(content)
            artifacts[dataset][name] = {"run_sha256": sha(folder / "run.json"), "predictions_sha256": sha(path)}
        for name in CONFIGURATIONS:
            for left, right in zip(observations["grid_grid"], observations[name], strict=True):
                require(left["id"] == right["id"] and left["observation"] == right["observation"],
                        "paired_actual_frames_or_prompt_changed")
        comparisons = {left + "_minus_" + right: paired(metrics[left], metrics[right]) for left, right in CONTRASTS}
        value = {"per_configuration": per_config, "paired_contrasts": comparisons}
        if dataset == "ovo":
            value["real_time_retention"] = {}
            for name, values in metrics.items():
                rt = [item for item in values if item["task"] in REALTIME]
                tasks = {item["task"] for item in rt}
                require(tasks == REALTIME, "all_six_OVO_real_time_tasks_required")
                value["real_time_retention"][name] = {"question_weighted": summary(rt),
                    "equal_task_macro_accuracy_percent": statistics.mean(
                        per_config[name]["per_task"][task]["strict_accuracy_percent"] for task in sorted(REALTIME))}
            value["real_time_paired_contrasts"] = {left + "_minus_" + right:
                paired([item for item in metrics[left] if item["task"] in REALTIME],
                       [item for item in metrics[right] if item["task"] in REALTIME]) for left, right in CONTRASTS}
            value["real_time_task_macro_paired_contrasts"] = {left + "_minus_" + right:
                paired_task_macro([item for item in metrics[left] if item["task"] in REALTIME],
                                  [item for item in metrics[right] if item["task"] in REALTIME])
                for left, right in CONTRASTS}
            value["per_task_paired_contrasts"] = {task: {left + "_minus_" + right:
                paired([item for item in metrics[left] if item["task"] == task],
                       [item for item in metrics[right] if item["task"] == task]) for left, right in CONTRASTS}
                for task in sorted({item["task"] for item in metrics["grid_grid"]})}
        per_dataset[dataset] = value
    training_costs = {}
    for arm, checkpoint in protocol["checkpoints"].items():
        path = Path(checkpoint).parent / "metrics.jsonl"
        values = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        require(values and values[-1].get("update") == 256, "complete_training_cost_log_required")
        training_costs[arm] = {"metrics_sha256": sha(path), "updates": 256,
            "mean_seconds_per_update": statistics.mean(value["seconds_per_update"] for value in values),
            "maximum_peak_allocated_gib": max(value.get("peak_allocated_gib_max", value.get("peak_allocated_gib_rank0", 0)) for value in values),
            "qa_presentations": 4096}
    result = {"complete": True, "anonymous": True, "all_six_complete_before_quality": True,
        "protocol": "full-history-matched-exploratory-final-v1", "package_sha256": package_sha,
        "protocol_sha256": sha(args.protocol), "model_release_sha256": protocol["model_release_sha256"],
        "per_dataset": per_dataset, "training_costs": training_costs, "private_artifact_hashes": artifacts,
        "primary_comparison": "nextqa full_full minus grid_full: matched inference geometry, training adaptation",
        "pipeline_comparison": "full_full minus grid_grid: unequal input prefix and accepted unequal train/inference cost",
        "readout_control": "grid_full minus grid_grid: inference geometry benefit without full-native training",
        "source_ids_or_predictions_exported": False, "new_trainable_module": False, "official_score": False,
        "automatic_scale_up_or_two_pp_gate": False, "project_wide_untouched_claim": False,
        "interpretation": ["The600-question/300-source NExT cohort is reused diagnostic development: the data identified this compression hypothesis.",
            "The674-question OVO cohort is reused development; task and real-time retention are co-reported.",
            "All contrasts and source-cluster bootstrap intervals are descriptive exploratory estimates; no adjusted confirmatory claim.",
            "Recovering a known full-inference gain is not evidence of training adaptation; use full_full versus grid_full for that question.",
            "Native dense prefixes and training time are intentionally unequal to pooled prefixes; measured costs are reported separately.",
            "This studies a native LM-LoRA training interface, adds no new trainable memory module, and is not a public official benchmark score."]}
    write(args.out, result)
    print(json.dumps({"complete": True, "all_six_complete": True, "final_report_sha256": sha(args.out)}))


if __name__ == "__main__":
    main()
