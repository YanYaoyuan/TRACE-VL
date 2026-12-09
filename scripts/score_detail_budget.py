"""Complete-only, source-paired scoring of fixed-budget detail controls.

No model imports. All five full512 unit populations must exist before prediction
contents are read. Random seeds are averaged per question, never extra sources.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

POLICIES = ("grid4", "random", "residual")
RANDOM_SEEDS = (17, 23, 41)
METRICS = ("option_normalized_gold_nll", "raw_accuracy", "parser_valid", "teacher_answer_eos_nll")
CONTRASTS = {"residual_minus_grid4": (-1, 0, 1), "random_minus_grid4": (-1, 1, 0),
             "residual_minus_random": (0, -1, 1)}
REQUIRED_TIMING = ("raw_greedy_seconds", "teacher_answer_eos_seconds", "cell_seconds",
                   "peak_allocated_GiB", "peak_reserved_GiB")


def need(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def hash_string(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def finite_tree(value):
    if isinstance(value, dict):
        return all(finite_tree(v) for v in value.values())
    if isinstance(value, list):
        return all(finite_tree(v) for v in value)
    return type(value) is not float or math.isfinite(value)


def finite_nonnegative(value):
    try:
        return type(value) in (int, float) and math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def raw_letter(response, options_count):
    """Same strict rule as history scorer: one stripped uppercase A--E."""
    need(isinstance(response, str) and type(options_count) is int and 2 <= options_count <= 5,
         "raw_response_and_valid_option_count_required")
    text = response.strip()
    return (ord(text) - ord("A") if len(text) == 1 and "A" <= text <= "E"
            and ord(text) - ord("A") < options_count else None)


def seeds(policy):
    return RANDOM_SEEDS if policy == "random" else (17,)


def require_coverage(root, ids):
    """Read directory entries only until all five512-ID populations exist."""
    names = {hashlib.sha256(qid.encode()).hexdigest() + ".json" for qid in ids}
    base, paths = Path(root) / "private/questions", {}
    need(base.is_dir(), "all_five_complete512_populations_required_before_quality_read")
    need({p.name for p in base.iterdir() if p.is_dir()} == set(POLICIES),
         "exact_three_policy_directories_required")
    for policy in POLICIES:
        folder = base / policy
        need({p.name for p in folder.iterdir() if p.is_dir()} == {f"seed{s}" for s in seeds(policy)},
             "exact_frozen_seed_populations_required")
        for seed in seeds(policy):
            cell = folder / f"seed{seed}"
            need({p.name for p in cell.glob("*.json")} == names,
                 "all_five_complete512_populations_required_before_quality_read")
            paths[policy, seed] = {qid: cell / (hashlib.sha256(qid.encode()).hexdigest() + ".json")
                                   for qid in ids}
    return paths


def load_complete(root):
    root = Path(root)
    run = read(root / "run.json")
    need(isinstance(run, dict) and finite_tree(run), "nonfinite_or_invalid_run_metadata")
    ids = run.get("expected_ids", [])
    need(isinstance(ids, list) and len(ids) == 512 and all(isinstance(qid, str) and qid for qid in ids)
         and len(set(ids)) == 512, "exact512_unique_expected_IDs_required")
    need(run.get("id") == digest({k: v for k, v in run.items() if k != "id"})
         and run.get("policies") == list(POLICIES) and run.get("random_seeds") == list(RANDOM_SEEDS)
         and run.get("engineering_only", False) is False,
         "canonical_frozen_run_identity_required")
    for field in ("config_sha256", "checkpoint_sha256"):
        need(hash_string(run.get(field)), "pinned_config_and_checkpoint_hashes_required")
    for field in ("source_group_by_id", "gold_by_id", "options_count_by_id", "observation_id_by_id"):
        need(isinstance(run.get(field), dict) and set(run[field]) == set(ids), "complete_frozen_ID_maps_required")
    for qid in ids:
        source, observation = run["source_group_by_id"][qid], run["observation_id_by_id"][qid]
        count, gold = run["options_count_by_id"][qid], run["gold_by_id"][qid]
        need(isinstance(source, str) and source and isinstance(observation, str) and observation
             and type(count) is int and 2 <= count <= 5 and type(gold) is int and 0 <= gold < count,
             "valid_frozen_source_observation_and_MC_metadata_required")
    paths = require_coverage(root, ids)
    # All populations are complete above. No available subset's scores were read.
    rows, unit_hashes, timing_keys = [], {}, None
    for qid in ids:
        row = {"id": qid, "source_group": run["source_group_by_id"][qid], "units": {}}
        budgets = []
        for policy in POLICIES:
            row["units"][policy] = []
            for seed in seeds(policy):
                path = paths[policy, seed][qid]
                unit = read(path)
                need(isinstance(unit, dict) and finite_tree(unit), "nonfinite_unit_metadata_or_scores")
                need(unit.get("run") == run["id"] and unit.get("id") == qid
                     and unit.get("source_group") == row["source_group"] and unit.get("policy") == policy
                     and type(unit.get("seed")) is int and unit["seed"] == seed
                     and type(unit.get("gold")) is int and unit["gold"] == run["gold_by_id"][qid]
                     and type(unit.get("options_count")) is int
                     and unit["options_count"] == run["options_count_by_id"][qid]
                     and unit.get("observation_id") == run["observation_id_by_id"][qid]
                     and unit.get("config_sha256") == run["config_sha256"]
                     and unit.get("checkpoint_sha256") == run["checkpoint_sha256"]
                     and unit.get("engineering_only", False) is False and unit.get("complete", True) is True,
                     "unit_identity_or_completion_changed")
                prediction = raw_letter(unit.get("raw_response"), unit["options_count"])
                stored = unit.get("raw_prediction")
                need((stored is None or type(stored) is int) and stored == prediction
                     and type(unit.get("parser_valid")) is bool and unit["parser_valid"] == (prediction is not None)
                     and type(unit.get("raw_accuracy")) is bool
                     and unit["raw_accuracy"] == (prediction is not None and prediction == unit["gold"]),
                     "strict_raw_parser_or_correctness_differs")
                need(all(finite_nonnegative(unit.get(m)) for m in (METRICS[0], METRICS[3])),
                     "finite_nonnegative_NLL_required")
                audit = unit.get("prefix_audit", {})
                need(isinstance(audit, dict), "actual_consistent_visual_token_budget_required")
                per_step, total = audit.get("visual_tokens_per_step"), audit.get("visual_tokens_total")
                need(isinstance(per_step, list) and per_step and all(type(v) is int and v > 0 for v in per_step)
                     and type(total) is int and total == sum(per_step), "actual_consistent_visual_token_budget_required")
                budgets.append((total, per_step))
                timing = unit.get("timing", {})
                need(isinstance(timing, dict) and set(REQUIRED_TIMING) <= set(timing)
                     and all(finite_nonnegative(v) for v in timing.values()), "finite_actual_resource_measurements_required")
                timing_keys = set(timing) if timing_keys is None else timing_keys
                need(set(timing) == timing_keys, "consistent_timing_fields_required")
                row["units"][policy].append(unit)
                unit_hashes[str(path.relative_to(root))] = sha(path)
        need(all(budget == budgets[0] for budget in budgets), "matched_visual_token_budget_required")
        rows.append(row)
    return run, rows, digest(unit_hashes)


def source_matrix(rows, fields=METRICS, *, timing=False):
    """Average read seeds within question, then questions within each source."""
    import numpy as np

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["source_group"]].append(row)
    need(len(grouped) >= 2, "at_least_two_source_groups_required")
    sources = sorted(grouped)
    matrix = np.empty((len(sources), len(POLICIES), len(fields)), dtype=np.float64)
    for i, source in enumerate(sources):
        for j, policy in enumerate(POLICIES):
            for k, field in enumerate(fields):
                values = []
                for row in grouped[source]:
                    units = row["units"][policy]
                    selected = [u["timing"][field] if timing else u[field] for u in units]
                    values.append(sum(selected) / len(selected))
                scale = 100. if not timing and field in ("raw_accuracy", "parser_valid") else 1.
                matrix[i, j, k] = scale * sum(values) / len(values)
    return sources, matrix


def interval(draws, point):
    import numpy as np

    low, high = map(float, np.quantile(draws, [.025, .975]))
    return {"estimate": float(point), "source_paired95_interval": [low, high],
            "direction": "positive" if low > 0 else "negative" if high < 0 else "unresolved"}


def paired_statistics(rows):
    import numpy as np

    sources, matrix = source_matrix(rows)
    point, rng = matrix.mean(0), np.random.default_rng(23)
    draws = []
    for offset in range(0, 4000, 128):
        indices = rng.integers(0, len(sources), size=(min(128, 4000 - offset), len(sources)))
        draws.append(matrix[indices].mean(1))
    draws = np.concatenate(draws, axis=0)
    contrasts = {}
    for name, weights in CONTRASTS.items():
        w = np.asarray(weights, dtype=np.float64)
        contrasts[name] = {}
        for k, metric in enumerate(METRICS):
            sign = -1. if metric in (METRICS[0], METRICS[3]) else 1.
            contrasts[name][metric] = interval(sign * (draws[:, :, k] @ w), sign * (point[:, k] @ w))
    return {"questions": len(rows), "source_groups": len(sources), "policy_order": list(POLICIES),
            "estimand": "Average seeds per question, questions within source, then equal source mean",
            "metric_units": {METRICS[0]: "nats", METRICS[3]: "nats", "raw_accuracy": "percent",
                             "parser_valid": "percent"},
            "policy_source_means": {p: {m: float(point[j, k]) for k, m in enumerate(METRICS)}
                                    for j, p in enumerate(POLICIES)},
            "higher_is_better_contrasts": contrasts,
            "bootstrap": {"replicates": 4000, "seed": 23, "generator": "numpy.default_rng/PCG64",
                          "shared_source_draws_all_policies_and_metrics": True,
                          "random_seeds_averaged_before_source_resampling": True,
                          "interval": "paired source percentile95", "multiplicity_adjusted": False,
                          "primary_metric": METRICS[0],
                          "raw_accuracy_parser_valid_and_teacher_NLL_are_secondary": True},
            "zero_crossing_is_not_equivalence": True}


def resource_summary(rows):
    import numpy as np

    fields = sorted(rows[0]["units"][POLICIES[0]][0]["timing"])
    _, matrix = source_matrix(rows, fields, timing=True)
    result = {}
    for j, policy in enumerate(POLICIES):
        measurements = {}
        units = [u for row in rows for u in row["units"][policy]]
        for k, field in enumerate(fields):
            question_values = [sum(u["timing"][field] for u in row["units"][policy]) / len(row["units"][policy])
                               for row in rows]
            measurements[field] = {"equal_source_mean": float(matrix[:, j, k].mean()),
                                   "seed_averaged_question_P50": float(np.quantile(question_values, .5)),
                                   "seed_averaged_question_P95": float(np.quantile(question_values, .95)),
                                   "maximum_observed_unit": max(u["timing"][field] for u in units)}
            if field in ("raw_greedy_seconds", "teacher_answer_eos_seconds", "cell_seconds"):
                measurements[field]["sum_over_actual_units"] = sum(u["timing"][field] for u in units)
        tokens = [row["units"][policy][0]["prefix_audit"]["visual_tokens_total"] for row in rows]
        result[policy] = {"units": len(units), "read_seeds": list(seeds(policy)), "timing": measurements,
                          "visual_tokens_total": {"question_mean": float(np.mean(tokens)),
                                                  "minimum": min(tokens), "maximum": max(tokens)}}
    return {"policies": result, "matched_token_counts_checked_per_question_all_read_seeds": True,
            "shared_sample_preparation_not_summed_as_extra_compute": True,
            "random_three_seed_actual_unit_compute_reported_separately_from_seed_averaged_quality": True}


def score(root):
    root = Path(root)
    run, rows, units_sha = load_complete(root)
    return {"schema": "trace-detail-budget-dev-report-v1", "complete": True, "quality_scored": True,
            "engineering_only": False, "run": run["id"], "run_sha256": sha(root / "run.json"),
            "config_sha256": run["config_sha256"], "checkpoint_sha256": run["checkpoint_sha256"],
            "scorer_sha256": sha(__file__), "units_sha256": units_sha,
            "coverage": {"expected_questions": 512, "questions_per_policy_seed": 512,
                         "unit_populations": 5, "total_units": 2560,
                         "all_complete_before_prediction_values_read": True,
                         "policies": list(POLICIES), "random_seeds": list(RANDOM_SEEDS)},
            "overall": paired_statistics(rows), "resources": resource_summary(rows),
            "scope": "Complete frozen512 reused-dev screening; three fixed-budget mechanical controls. Not official or novelty evidence.",
            "interpretation": ["Positive NLL contrasts mean candidate has lower gold-choice NLL.",
                "Raw accuracy reparses raw responses with the strict stripped uppercase A-E rule; invalid responses remain wrong.",
                "Option-normalized NLL and teacher-answer/EOS NLL are distinct diagnostics, never greedy accuracy.",
                "The runner must establish unforced greedy generation and checkpoint/observation provenance.",
                "Read seeds are not independent source groups, and token equality does not establish equal compute."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    raw = json.dumps(score(args.root), indent=2, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        need(args.out.read_text() == raw, "immutable_complete_report_changed")
    else:
        temporary = args.out.with_name(args.out.name + ".partial")
        temporary.write_text(raw)
        temporary.replace(args.out)


if __name__ == "__main__":
    main()
