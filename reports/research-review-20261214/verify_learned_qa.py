#!/usr/bin/env python3
"""Independent saved-output verifier for the complete learned-writer QA run.

Uses only stdlib and NumPy. No project modules, Torch, GPU, model, media or
network calls. Originals are read-only; --out publishes exactly one fresh JSON
receipt. Reconstructs strict raw accuracy, source-weighted means, all 4,000-draw
paired intervals, and resource summaries from all 1,536 saved prediction units.
This verifies saved-output arithmetic/provenance, not original model execution.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ARMS = ("grid4", "mean", "upper_tail")
METRICS = ("option_normalized_gold_nll", "raw_accuracy", "parser_valid", "teacher_answer_eos_nll")
COSTS = ("raw_greedy_seconds", "teacher_answer_eos_seconds", "cell_seconds", "peak_allocated_GiB", "peak_reserved_GiB")
PAIRS = (("mean_minus_grid4", 1, 0), ("upper_tail_minus_grid4", 2, 0), ("upper_tail_minus_mean", 2, 1))
TOLERANCE = 1e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def no_duplicates(pairs):
    value = {}
    for key, item in pairs:
        require(key not in value, "duplicate JSON key: " + key)
        value[key] = item
    return value


def finite_tree(value):
    if isinstance(value, dict):
        return all(finite_tree(v) for v in value.values())
    if isinstance(value, list):
        return all(finite_tree(v) for v in value)
    return type(value) is not float or math.isfinite(value)


def document(path):
    raw = Path(path).read_bytes()
    value = json.loads(raw, object_pairs_hook=no_duplicates)
    require(finite_tree(value), "nonfinite JSON: " + str(path))
    return value, hashlib.sha256(raw).hexdigest()


def nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def parse_response(text, options):
    require(isinstance(text, str), "raw response must be text")
    value = text.strip()
    if len(value) == 1 and value in "ABCDE" and ord(value) - ord("A") < options:
        return ord(value) - ord("A")
    return None


def prefix(unit):
    a = unit["prefix_audit"]
    counts, total, times = a["visual_tokens_per_step"], a["visual_tokens_total"], a["observed_frame_times"]
    require(isinstance(counts, list) and len(counts) >= 2
            and all(type(n) is int and n > 0 for n in counts)
            and type(total) is int and total == sum(counts), "invalid actual token budget")
    require(a["recent_dense_steps"] == 2 and a["full_FA"] is True
            and a["native_MRoPE_preserved"] is True, "prefix policy flags differ")
    require(isinstance(times, list) and len(times) == len(counts)
            and all(isinstance(pair, list) and pair and all(nonnegative(t) for t in pair) for pair in times)
            and nonnegative(a["actual_query_time"]), "invalid recorded observed prefix")
    return total, counts, times, a["actual_query_time"]


def verify_writer(reference, arm):
    checkpoint = Path(reference["checkpoint"])
    receipt, complete_sha = document(checkpoint / "complete.json")
    run, _ = document(checkpoint.parent / "run.json")
    completion, _ = document(checkpoint.parent / "completion.json")
    require(complete_sha == reference["complete_sha256"], "writer completion bytes changed: " + arm)
    require(run["id"] == canonical({k: v for k, v in run.items() if k != "id"})
            and run["id"] == reference["writer_run"] and run["arm"] == arm,
            "writer canonical identity changed: " + arm)
    require(receipt["complete"] is True and receipt["run"] == run["id"]
            and receipt["update"] == 256 and run["recipe"]["updates"] == 256
            and checkpoint.name == "checkpoint-000256", "writer is not final256: " + arm)
    require(sha(checkpoint / "training.pt") == receipt["training_sha256"]
            and receipt["parameter_sha256"] == reference["parameter_sha256"], "writer checkpoint bytes changed: " + arm)
    require(completion["complete"] is True and completion["run"] == run["id"]
            and completion["update"] == 256 and completion["parameter_sha256"] == reference["parameter_sha256"]
            and completion["actual_order_sha256"] == reference["actual_order_sha256"], "writer training receipt changed: " + arm)
    require(sha(run["label_manifest"]) == reference["label_manifest_sha256"], "writer label manifest changed: " + arm)
    return run


def compare_numbers(expected, observed, where, differences):
    """Visit every numeric field in a reconstructed overall/resource object."""
    if isinstance(expected, dict):
        require(isinstance(observed, dict) and set(expected) <= set(observed), "missing report keys at " + where)
        for key, value in expected.items():
            compare_numbers(value, observed[key], where + "." + key, differences)
    elif isinstance(expected, list):
        require(isinstance(observed, list) and len(expected) == len(observed), "report list shape differs at " + where)
        for index, value in enumerate(expected):
            compare_numbers(value, observed[index], where + "[%d]" % index, differences)
    elif type(expected) in (int, float):
        require(type(observed) in (int, float) and math.isfinite(observed), "non-numeric report field at " + where)
        error = abs(float(expected) - float(observed))
        differences.append(error)
        require(error <= TOLERANCE, "numeric mismatch at %s: reconstructed=%r reported=%r error=%r" % (where, expected, observed, error))
    else:
        require(type(expected) is type(observed) and expected == observed, "report metadata mismatch at " + where)


def verify(root):
    root = Path(root).resolve()
    run, run_sha = document(root / "run.json")
    report, report_sha = document(root / "report.json")
    require(run["schema"] == "trace-learned-detail-evaluation-run-v1"
            and run["id"] == canonical({k: v for k, v in run.items() if k != "id"})
            and run["arms"] == list(ARMS) and run["reader_trainable"] is False
            and run["full_history_FA"] is True and run["recent_dense_steps"] == 2,
            "canonical fixed evaluation identity required")
    require(report["schema"] == "trace-learned-detail-complete512-report-v1"
            and report["complete"] is True and report["quality_scored"] is True
            and report["run"] == run["id"] and report["run_sha256"] == run_sha
            and report["config_sha256"] == run["config_sha256"]
            and report["checkpoint_sha256"] == run["checkpoint_sha256"]
            and report["scorer_sha256"] == run["source_sha256"]["scripts/evaluate_learned_detail.py"], "complete report identity changed")
    ids = run["expected_ids"]
    require(len(ids) == len(set(ids)) == 512 and all(isinstance(q, str) and q for q in ids), "exact512 unique IDs required")
    for field in ("source_group_by_id", "gold_by_id", "options_count_by_id", "observation_id_by_id"):
        require(set(run[field]) == set(ids), "incomplete identity map: " + field)
    baseline = Path(run["baseline_root"])
    original, original_sha = document(baseline / "run.json")
    base_report, base_report_sha = document(baseline / "report.json")
    require(original == run["baseline_run"] and original_sha == run["baseline_run_sha256"]
            and base_report_sha == run["baseline_report_sha256"] and base_report["complete"] is True,
            "frozen baseline identity changed")
    require(original["id"] == canonical({k: v for k, v in original.items() if k != "id"}), "invalid baseline canonical ID")
    for field in ("source_group_by_id", "gold_by_id", "options_count_by_id", "observation_id_by_id"):
        require(original[field] == run[field], "baseline and candidate maps differ: " + field)
    expected_names = {hashlib.sha256(q.encode()).hexdigest() + ".json" for q in ids}
    folders = {"grid4": baseline / "private/questions/grid4/seed17",
               "mean": root / "private/questions/mean", "upper_tail": root / "private/questions/upper_tail"}
    # Establish all three complete populations before reading any quality unit.
    for arm, folder in folders.items():
        require(folder.is_dir() and {p.name for p in folder.glob("*.json")} == expected_names,
                "incomplete/extra prediction population: " + arm)
    require(set(run["writers"]) == {"mean", "upper_tail"}, "two distinct learned-writer identities required")
    writer_runs = {arm: verify_writer(run["writers"][arm], arm) for arm in ("mean", "upper_tail")}
    for key in ("matched_recipe_sha256", "initial_parameter_sha256", "actual_order_sha256", "label_manifest_sha256"):
        require(run["writers"]["mean"][key] == run["writers"]["upper_tail"][key], "writer pairing differs: " + key)
    require(report["provenance"]["writers"] == run["writers"]
            and report["provenance"]["baseline_recomputed"] is False, "report provenance differs")

    grouped = defaultdict(list)
    rows, cost_rows, token_rows, hashes, grid_hashes, snapshots = [], [], [], {}, {}, {}
    parser_count = 0
    for qid in ids:
        source, gold, options = run["source_group_by_id"][qid], run["gold_by_id"][qid], run["options_count_by_id"][qid]
        require(isinstance(source, str) and source and type(options) is int and 2 <= options <= 5
                and type(gold) is int and 0 <= gold < options, "invalid source or gold metadata")
        grouped[source].append(len(rows))
        values, costs, tokens, signatures = [], [], [], []
        filename = hashlib.sha256(qid.encode()).hexdigest() + ".json"
        for arm in ARMS:
            path = folders[arm] / filename
            unit, pin = document(path)
            snapshots[path] = pin; hashes[arm + "/" + filename] = pin
            if arm == "grid4":
                grid_hashes[filename] = pin
            identity = original if arm == "grid4" else run
            require(unit["id"] == qid and unit["run"] == identity["id"]
                    and unit["source_group"] == source and unit["gold"] == gold and type(unit["gold"]) is int
                    and unit["options_count"] == options and type(unit["options_count"]) is int
                    and unit["seed"] == 17 and type(unit["seed"]) is int
                    and unit["config_sha256"] == identity["config_sha256"]
                    and unit["checkpoint_sha256"] == run["checkpoint_sha256"]
                    and unit["observation_id"] == run["observation_id_by_id"][qid]
                    and unit.get("engineering_only", False) is False and unit.get("complete", True) is True,
                    "prediction identity changed: " + arm + "/" + qid)
            if arm == "grid4":
                require(unit["policy"] == "grid4", "baseline policy differs")
            else:
                reference = run["writers"][arm]
                detail = unit["prefix_audit"]["detail_selection"]
                proof = detail["writer_checkpoint"]
                require(unit["policy"] == "learned_utility" and unit["writer_arm"] == arm
                        and unit["writer_identity"] == reference and detail["policy"] == "learned_utility"
                        and detail["writer_parameter_sha256"] == reference["parameter_sha256"]
                        and detail["writer_checkpoint_verified"] is True and detail["writer_frozen_external_component"] is True
                        and detail["writer_registered_for_QA_training"] is False
                        and proof["writer_run"] == reference["writer_run"] and proof["writer_arm"] == arm
                        and proof["parameter_sha256"] == reference["parameter_sha256"]
                        and proof["label_manifest_sha256"] == reference["label_manifest_sha256"],
                        "actual frozen writer proof differs: " + arm + "/" + qid)
            prediction = parse_response(unit["raw_response"], options)
            correct, valid = prediction is not None and prediction == gold, prediction is not None
            require((unit["raw_prediction"] is None or type(unit["raw_prediction"]) is int)
                    and unit["raw_prediction"] == prediction and type(unit["raw_accuracy"]) is bool
                    and unit["raw_accuracy"] == correct and type(unit["parser_valid"]) is bool
                    and unit["parser_valid"] == valid, "strict raw parser differs: " + arm + "/" + qid)
            require(nonnegative(unit[METRICS[0]]) and nonnegative(unit[METRICS[3]]), "invalid saved NLL")
            require(all(nonnegative(v) for v in unit["timing"].values())
                    and set(COSTS) <= set(unit["timing"]), "invalid saved resource values")
            signatures.append(prefix(unit)); parser_count += 1
            values.append([unit[METRICS[0]], float(correct), float(valid), unit[METRICS[3]]])
            costs.append([unit["timing"][field] for field in COSTS])
            tokens.append(unit["prefix_audit"]["visual_tokens_total"])
        require(all(v == signatures[0] for v in signatures), "actual paired prefix/token/query mismatch: " + qid)
        rows.append(values); cost_rows.append(costs); token_rows.append(tokens)
    require(canonical(grid_hashes) == run["baseline_grid4_units_sha256"], "baseline grid4 bytes changed")
    require(canonical(hashes) == report["units_sha256"], "complete prediction-set bytes changed")

    sources = sorted(grouped)
    require(len(sources) >= 2, "at least two sources required")
    matrix = np.empty((len(sources), 3, 4), dtype=np.float64)
    cost_matrix = np.empty((len(sources), 3, len(COSTS)), dtype=np.float64)
    for i, source in enumerate(sources):
        indices = grouped[source]
        for arm in range(3):
            for metric in range(4):
                scale = 100. if metric in (1, 2) else 1.
                matrix[i, arm, metric] = scale * sum(rows[j][arm][metric] for j in indices) / len(indices)
            for metric in range(len(COSTS)):
                cost_matrix[i, arm, metric] = sum(cost_rows[j][arm][metric] for j in indices) / len(indices)
    point = matrix.mean(axis=0)
    rng, replicates = np.random.default_rng(23), []
    for start in range(0, 4000, 128):
        chosen = rng.integers(0, len(sources), size=(min(128, 4000-start), len(sources)))
        replicates.append(matrix[chosen].mean(axis=1))
    replicates = np.concatenate(replicates, axis=0)
    effects = {}
    for name, candidate, baseline_index in PAIRS:
        effects[name] = {}
        for metric, label in enumerate(METRICS):
            sign = -1. if "nll" in label else 1.
            intervals = np.quantile(sign * (replicates[:, candidate, metric] - replicates[:, baseline_index, metric]), [.025, .975])
            low, high = float(intervals[0]), float(intervals[1])
            effects[name][label] = {"estimate": float(sign * (point[candidate, metric] - point[baseline_index, metric])),
                "source_paired95_interval": [low, high],
                "direction": "positive" if low > 0 else "negative" if high < 0 else "unresolved"}
    overall = {"questions": len(ids), "source_groups": len(sources), "arm_order": list(ARMS),
        "arm_source_means": {arm: {label: float(point[i, m]) for m, label in enumerate(METRICS)} for i, arm in enumerate(ARMS)},
        "higher_is_better_contrasts": effects,
        "metric_units": {label: "nats" if "nll" in label else "percent" for label in METRICS},
        "bootstrap": {"replicates": 4000, "seed": 23, "generator": "numpy.default_rng/PCG64",
            "shared_source_draws_all_arms_and_metrics": True, "interval": "paired source percentile95",
            "multiplicity_adjusted": False, "primary_metric": METRICS[0]}, "zero_crossing_is_not_equivalence": True}
    resources = {"arms": {}, "matched_token_counts_and_actual_prefixes_checked_per_question": True,
        "baseline_and_learned_timings_measured_in_separate_jobs": True,
        "sample_feature_preparation_not_summed_as_extra_compute": True}
    for arm_index, arm in enumerate(ARMS):
        measured = {}
        for metric, label in enumerate(COSTS):
            values = [row[arm_index][metric] for row in cost_rows]
            measured[label] = {"equal_source_mean": float(cost_matrix[:, arm_index, metric].mean()),
                "question_P50": float(np.quantile(values, .5)), "question_P95": float(np.quantile(values, .95)),
                "maximum_observed_unit": max(values)}
            if label.endswith("seconds"):
                measured[label]["sum_over_actual_units"] = sum(values)
        tokens = [row[arm_index] for row in token_rows]
        resources["arms"][arm] = {"units": len(ids), "timing": measured,
            "visual_tokens_total": {"question_mean": float(np.mean(tokens)), "minimum": min(tokens), "maximum": max(tokens)},
            "baseline_compute_reused": arm == "grid4"}
    differences = []
    compare_numbers(overall, report["overall"], "overall", differences)
    compare_numbers(resources, report["resources"], "resources", differences)
    require(report["coverage"] == {"expected_questions": 512, "questions_per_arm": 512, "arms": list(ARMS),
            "unit_populations": 3, "total_units": 1536, "new_learned_units": 1024,
            "all_complete_before_prediction_values_read": True}, "report coverage differs")
    # Guard against inputs changing while arithmetic was reconstructed.
    for path, pin in snapshots.items():
        require(sha(path) == pin, "prediction file changed during verification: " + str(path))
    require(sha(root / "run.json") == run_sha and sha(root / "report.json") == report_sha,
            "run/report changed during verification")
    require(not any(name == "torch" or name.startswith("torch.") or name == "trace_vl" or name.startswith("trace_vl.") for name in sys.modules),
            "forbidden GPU/model/project import")
    return {"schema": "trace-independent-learned-QA-verification-v1", "passed": True,
        "verified_at_UTC": datetime.now(timezone.utc).isoformat(), "root": str(root),
        "verifier_sha256": sha(__file__), "numpy_version": np.__version__,
        "run_sha256": run_sha, "report_sha256": report_sha, "units_sha256": canonical(hashes),
        "baseline_grid4_units_sha256": canonical(grid_hashes), "run_id": run["id"],
        "prediction_units_checked": parser_count, "questions_per_arm": len(ids), "source_groups": len(sources),
        "numeric_comparisons": len(differences), "max_absolute_error": max(differences, default=0.),
        "absolute_tolerance": TOLERANCE, "bootstrap_draws": 4000, "bootstrap_seed": 23,
        "complete_coverage_before_quality_read": True, "all_input_bytes_preserved": True,
        "strict_raw_reparser_passed": True, "writer_receipt_and_saved_state_file_hashes_passed": True,
        "paired_actual_prefix_budget_checks_passed": True, "shared_source_bootstrap_passed": True,
        "no_Torch_or_project_imports": True, "no_GPU_model_media_or_network_execution": True,
        "reconstructed_overall": overall,
        "scope": "Independent saved-output arithmetic, identity, byte-hash and audit-metadata reconstruction; not re-execution of model, media, logits, or tensor parameter fingerprints."}


def publish(path, payload):
    path = Path(path).resolve(); path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.exists(), "receipt path must be fresh")
    fd, temporary = tempfile.mkstemp(prefix=".independent-verifier-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        receipt = verify(args.root)
    except Exception as error:
        receipt = {"schema": "trace-independent-learned-QA-verification-v1", "passed": False,
            "verified_at_UTC": datetime.now(timezone.utc).isoformat(), "root": str(args.root.resolve()),
            "verifier_sha256": sha(__file__), "error_type": type(error).__name__, "error": str(error),
            "no_GPU_model_media_or_network_execution": True}
        publish(args.out, receipt)
        print(json.dumps(receipt, sort_keys=True)); raise SystemExit(1)
    publish(args.out, receipt)
    print(json.dumps({k: receipt[k] for k in ("passed", "prediction_units_checked", "source_groups", "numeric_comparisons", "max_absolute_error", "report_sha256")}, sort_keys=True))


if __name__ == "__main__":
    main()
