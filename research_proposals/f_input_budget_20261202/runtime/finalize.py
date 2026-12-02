"""Final-only anonymous CPU analysis after all four complete populations."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics

from contract import ARMS, authenticate_package, complete_populations, read, require, sha, validate_binding, write


def percentile(values, probability):
    values = sorted(values)
    index = (len(values) - 1) * probability
    low = int(index)
    fraction = index - low
    return values[low] if not fraction else values[low] * (1 - fraction) + values[low + 1] * fraction


def paired(left, right):
    groups = defaultdict(list)
    for a, b in zip(left, right, strict=True):
        require(a["id"] == b["id"] and a["source"] == b["source"], "paired_population_differs")
        groups[a["source"]].append((a["nll"] - b["nll"], a["correct"] - b["correct"]))
    keys = sorted(groups)
    differences = [value for key in keys for value in groups[key]]
    rng = random.Random(23)
    samples = [[], []]
    for _ in range(4000):
        values = [item for _ in keys for item in groups[keys[rng.randrange(len(keys))]]]
        for index in (0, 1):
            samples[index].append(statistics.mean(value[index] for value in values))
    return {"questions": len(left), "source_clusters": len(keys), "bootstrap_draws": 4000, "seed": 23,
        "nll": {"delta_left_minus_right": statistics.mean(value[0] for value in differences),
            "ci95": [percentile(samples[0], p) for p in (.025, .975)]},
        "accuracy_pp": {"delta_left_minus_right": 100 * statistics.mean(value[1] for value in differences),
            "ci95": [100 * percentile(samples[1], p) for p in (.025, .975)]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "binding", "manifest", "media-index", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    package, protocol, package_sha = authenticate_package()
    binding = validate_binding(args.binding, args.manifest, args.media_index)
    require(not args.out.exists(), "fresh_final_output_required")
    runs = complete_populations(args.root, args.binding, package_sha)
    # Only after all identities and complete filename sets pass do we open units.
    records = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    records = {row["id"]: row for row in records if row["split"] == binding["split"]}
    require(len(records) == binding["questions"], "complete_pinned_manifest_required")
    per_arm, metrics, observations, artifact_hashes = {}, {}, {}, {}
    for arm in ARMS:
        run, values, predictions = runs[arm], [], []
        require(set(run["ids"]) == set(records), "manifest_run_population_differs")
        for key in run["ids"]:
            row = records[key]
            path = args.root / "eval" / arm / "questions" / (hashlib.sha256(key.encode()).hexdigest() + ".json")
            item = read(path)
            require(item.get("run") == run["id"] and item.get("id") == key and item.get("arm") == arm,
                    "unit_identity_differs")
            logits, gold = item["option_logits"], row["answer"]
            require(type(gold) is int and 0 <= gold < len(logits) == len(row["options"])
                    and all(type(v) in (int, float) and math.isfinite(v) for v in logits), "invalid_final_logits")
            peak = max(logits)
            nll = math.log(math.fsum(math.exp(value - peak) for value in logits)) + peak - logits[gold]
            match = re.fullmatch(r"\s*([A-Z])[.)]?\s*", item["answer"])
            correct = bool(match and ord(match[1]) - 65 == gold)
            require(item["correct"] is correct and item["generation"]["response"] == item["answer"]
                    and item["generation"]["token_ids"] == item["token_ids"]
                    and math.isclose(item["gold_option_nll"], nll, rel_tol=1e-6, abs_tol=1e-6),
                    "saved_metrics_or_raw_output_do_not_reproduce")
            values.append({"id": key, "source": row.get("source_group") or row["video"], "nll": nll, "correct": int(correct)})
            predictions.append(item)
        metrics[arm], observations[arm] = values, predictions
        n = len(values)
        cost_keys = ("prefix_tokens", "observed_dense_visual_tokens", "actual_frame_count")
        per_arm[arm] = {"questions": n, "strict_accuracy_percent": 100 * statistics.mean(v["correct"] for v in values),
            "option_normalized_gold_NLL": statistics.mean(v["nll"] for v in values),
            "geometry": run["geometry"], "actual_budget": {key: {
                "min": min(p["architecture"][key] for p in predictions),
                "mean": statistics.mean(p["architecture"][key] for p in predictions),
                "max": max(p["architecture"][key] for p in predictions)} for key in cost_keys},
            "mean_sample_preparation_seconds": statistics.mean(p["timing"]["sample_preparation_seconds"] for p in predictions),
            "mean_LM_generation_seconds": statistics.mean(p["timing"]["generation_seconds"] for p in predictions),
            "mean_end_to_end_seconds": statistics.mean(p["timing"]["total_seconds"] for p in predictions),
            "peak_allocated_bytes": max(p["memory"]["peak_allocated_bytes"] for p in predictions),
            "peak_reserved_bytes": max(p["memory"]["peak_reserved_bytes"] for p in predictions),
            "vision_cache_hits": sum(p["timing"]["vision_cache_hit"] for p in predictions),
            "vision_cache_writes": sum(p["timing"]["vision_cache_write"] for p in predictions)}
        prediction_path = args.root / "eval" / arm / "predictions.jsonl"
        content = "".join(json.dumps(p, allow_nan=False) + "\n" for p in predictions)
        require(not prediction_path.exists() or prediction_path.read_text() == content,
                "existing_final_predictions_changed")
        prediction_path.write_text(content)
        artifact_hashes[arm] = {"run_sha256": sha(args.root / "eval" / arm / "run.json"), "predictions_sha256": sha(prediction_path)}
    for left, right in (("A128_grid4", "B128_full"), ("C256_grid4", "D256_full")):
        require(runs[left]["producer"] == runs[right]["producer"], "same_cap_feature_producer_differs")
        for a, b in zip(observations[left], observations[right], strict=True):
            require(a["observation"] == b["observation"], "same_cap_actual_frames_or_prompt_differ")
    changed_recent = sum(a["observation"]["frame_indices"][-4:] != b["observation"]["frame_indices"][-4:]
        for a, b in zip(observations["A128_grid4"], observations["C256_grid4"], strict=True))
    contrasts = {left + "_minus_" + right: paired(metrics[left], metrics[right])
        for left, right in protocol["contrasts"]}
    def differences(left, right):
        return [{"id": a["id"], "source": a["source"], "nll": a["nll"] - b["nll"],
            "correct": a["correct"] - b["correct"]} for a, b in zip(metrics[left], metrics[right], strict=True)]
    interaction = paired(differences("D256_full", "C256_grid4"), differences("B128_full", "A128_grid4"))
    result = {"complete": True, "anonymous": True, "all_four_complete_before_quality": True,
        "protocol": protocol["protocol"], "package_sha256": package_sha,
        "protocol_sha256": sha(package / "protocol.json"), "data_binding_sha256": sha(args.binding),
        "checkpoint_complete_sha256": protocol["checkpoint_complete_sha256"],
        "questions_per_arm": binding["questions"], "source_clusters": binding["source_clusters"],
        "data_exposure_scope": "documented-current-F-lineage-plus-documented-mainline-development-v1",
        "independent_from_current_F_training_and_documented_development": True,
        "project_wide_exposure_audit_complete": False,
        "project_unknown_legacy_archive_audit_pending": True,
        "per_arm": per_arm, "paired_contrasts": contrasts, "factorial_interaction": interaction,
        "recent_four_frames_changed_by_sampling_budget": {"questions": changed_recent, "of": binding["questions"]},
        "private_artifact_hashes": artifact_hashes, "source_ids_or_raw_predictions_exported": False,
        "inference_only": True, "new_architecture_benefit_established": False,
        "automatic_training_or_selection": False, "official_score": False,
        "interpretation": protocol["interpretation"] + [
            "Intervals are descriptive exploratory sensitivity estimates for four preplanned contrasts; no multiple-comparison correction or architecture kill-rule is applied.",
            "Cold-cache and shared-cache timing differ; LM generation time excludes feature preparation but includes native prefix packing and decode.",
            "Memory and runtime are stress measurements, not energy use or a matched-throughput benchmark."]}
    write(args.out, result)
    print(json.dumps({"complete": True, "all_four_complete": True, "final_report_sha256": sha(args.out)}))


if __name__ == "__main__":
    main()
