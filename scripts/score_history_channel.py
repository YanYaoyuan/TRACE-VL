"""Complete-only, source-paired analysis of the frozen history-channel 2x2 dev pass.

No model imports. All four complete ID populations must exist before prediction
values are read. This is development analysis, not an official benchmark score.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

ARMS = ("capacity", "protected")
POLICIES = ("full", "drop_old_visual")
CELLS = ("capacity/full", "protected/full", "capacity/drop_old_visual", "protected/drop_old_visual")
CONTRASTS = {
    "full_protected_minus_capacity": (-1, 1, 0, 0),
    "restricted_protected_minus_capacity": (0, 0, -1, 1),
    "interaction_restricted_minus_full": (1, -1, -1, 1),
}
METRICS = ("option_normalized_gold_nll", "raw_accuracy", "parser_valid", "teacher_answer_eos_nll")
RESOURCE_FIELDS = ("sample_features_seconds", "raw_greedy_seconds", "teacher_answer_eos_seconds",
                   "cell_seconds", "peak_allocated_GiB", "peak_reserved_GiB")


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


def raw_letter(response, options_count):
    """Exact evaluator rule: one stripped uppercase A--E, in the option range."""
    need(isinstance(response, str) and type(options_count) is int and 2 <= options_count <= 5,
         "raw_response_and_valid_option_count_required")
    text = response.strip()
    return ord(text) - ord("A") if len(text) == 1 and "A" <= text <= "E" and ord(text) - ord("A") < options_count else None


def require_coverage(root, ids):
    """Inspect filenames only; never read an available subset's prediction data."""
    need(ids and len(ids) == len(set(ids)), "unique_frozen_IDs_required")
    names = {hashlib.sha256(value.encode()).hexdigest() + ".json" for value in ids}
    paths = {}
    for cell in CELLS:
        folder = Path(root) / "private/questions" / cell
        need({path.name for path in folder.glob("*.json")} == names,
             "all_four_complete_frozen_ID_populations_required_before_quality_read")
        paths[cell] = {qid: folder / (hashlib.sha256(qid.encode()).hexdigest() + ".json") for qid in ids}
    return paths


def finite_nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def validate_audit(unit, policy):
    audit = unit.get("history_attention", {})
    need(audit.get("history_FA_policy") == policy
         and audit.get("full_attention_layers") == [3, 7, 11, 15, 19, 23, 27, 31]
         and all(audit.get(key) is True for key in ("native_linear_and_protected_states_unchanged",
             "pruned_before_any_question_token", "original_MRoPE_retained", "historical_text_KV_retained", "one_shot_prefill"))
         and audit.get("constant_memory_streaming_claim") is False
         and audit.get("indirect_history_in_GDN_and_retained_KV_removed") is False,
         "declared_history_intervention_scope_required")
    for key in ("prefill_tokens", "retained_KV_tokens_before_question", "dropped_visual_tokens",
                "KV_bytes_before_question_before_pruning", "KV_bytes_before_question_after_pruning"):
        need(type(audit.get(key)) is int and audit[key] >= 0, "actual_KV_counts_required")
    need(audit["prefill_tokens"] > 0
         and audit["retained_KV_tokens_before_question"] + audit["dropped_visual_tokens"] == audit["prefill_tokens"]
         and audit.get("absolute_token_offset") == audit["prefill_tokens"]
         and audit["KV_bytes_before_question_after_pruning"] <= audit["KV_bytes_before_question_before_pruning"],
         "consistent_absolute_offsets_and_actual_KV_counts_required")
    if policy == "full":
        need(audit["dropped_visual_tokens"] == 0
             and audit["KV_bytes_before_question_after_pruning"] == audit["KV_bytes_before_question_before_pruning"],
             "full_access_reference_must_not_evict")


def load_complete(config_path, root):
    config_path, root = Path(config_path), Path(root)
    config, run = read(config_path), read(root / "run.json")
    need(config.get("schema") == "trace-history-attention-2x2-dev-v1"
         and config.get("dev_count") == 512 and config.get("attention_policies") == list(POLICIES)
         and config.get("analysis", {}).get("cluster_key") == "source_group"
         and config["analysis"].get("replicates") == 4000
         and config["analysis"].get("bootstrap_seed") == 23,
         "frozen512_source_paired_analysis_required")
    need(sha(config["dev_manifest"]) == config["dev_manifest_sha256"], "frozen_dev_manifest_changed")
    manifest = [json.loads(line) for line in Path(config["dev_manifest"]).read_text().splitlines() if line.strip()]
    ids = [row["id"] for row in manifest]
    need(len(ids) == len(set(ids)) == 512 and all(isinstance(qid, str) and qid for qid in ids), "exact512_unique_dev_IDs_required")
    need(run.get("id") == digest({k: v for k, v in run.items() if k != "id"})
         and run.get("config_sha256") == sha(config_path) and run.get("core_sha256") == config["core_sha256"]
         and run.get("ids") == sorted(ids) and run.get("engineering_only") is False
         and run.get("source_group_by_id") == {row["id"]: row["source_group"] for row in manifest},
         "canonical_frozen_dev_run_identity_required")
    paths = require_coverage(root, ids)
    # Completeness is established above, before any raw predictions/NLLs are read.
    result, unit_hashes = [], {}
    for record in manifest:
        qid, source = record["id"], record["source_group"]
        count, gold = len(record["options"]), record["answer"]
        need(isinstance(source, str) and source and type(gold) is int and 0 <= gold < count <= 5
             and record.get("mixture_family") in ("general", "temporal"), "legitimate_frozen_MC_record_required")
        row = {"id": qid, "source_group": source, "mixture_family": record["mixture_family"], "cells": {}}
        observations, token_ids, prefill = [], [], []
        for cell in CELLS:
            arm, policy = cell.split("/")
            path, value = paths[cell][qid], read(paths[cell][qid])
            prediction = raw_letter(value.get("raw_response"), count)
            need(value.get("run") == run["id"] and value.get("id") == qid and value.get("source_group") == source
                 and value.get("arm") == arm and value.get("policy") == policy
                 and value.get("gold") == gold and type(value.get("gold")) is int
                 and value.get("options_count") == count and value.get("mixture_family") == row["mixture_family"]
                 and value.get("engineering_only") is False and value.get("core_sha256") == config["core_sha256"]
                 and value.get("config_sha256") == sha(config_path)
                 and value.get("checkpoint_complete_sha256") == config["final_checkpoints"][arm]["complete_sha256"]
                 == run["checkpoints"][arm]["complete_sha256"], "complete_dev_unit_identity_differs")
            need(value.get("raw_prediction") == prediction
                 and type(value.get("parser_valid")) is bool and value["parser_valid"] == (prediction is not None)
                 and type(value.get("raw_accuracy")) is bool and value["raw_accuracy"] == (prediction == gold),
                 "raw_parser_or_correctness_differs")
            letters = value.get("option_token_ids", [])
            need(len(letters) == len(set(letters)) == count and all(type(t) is int and t >= 0 for t in letters)
                 and type(value.get("option_prediction")) is int and 0 <= value["option_prediction"] < count
                 and type(value.get("option_accuracy")) is bool
                 and value["option_accuracy"] == (value["option_prediction"] == gold),
                 "distinct_single_token_choices_and_option_prediction_required")
            need(all(finite_nonnegative(value.get(metric)) for metric in (METRICS[0], METRICS[3])), "finite_nonnegative_NLL_required")
            need(all(finite_nonnegative(value.get("timing", {}).get(key)) for key in RESOURCE_FIELDS), "finite_actual_resource_measurements_required")
            observation = value.get("observation", {})
            need(isinstance(observation, dict) and observation.get("frame_indices")
                 and observation.get("frame_times") and observation.get("decoded_rgb_sha256"),
                 "actual_frozen_frame_observation_audit_required")
            validate_audit(value, policy)
            row["cells"][cell] = value
            observations.append(observation)
            token_ids.append(letters)
            prefill.append(value["history_attention"]["prefill_tokens"])
            unit_hashes[cell + "/" + path.name] = sha(path)
        need(all(observation == observations[0] for observation in observations)
             and all(letters == token_ids[0] for letters in token_ids) and len(set(prefill)) == 1,
             "all_four_cells_must_use_identical_actual_observations_and_choice_tokens")
        result.append(row)
    return config, run, result, digest(unit_hashes)


def source_matrix(rows, metrics=METRICS):
    """Question means within each source, followed by equal source weighting."""
    import numpy as np

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["source_group"]].append(row)
    need(bool(grouped), "nonempty_source_population_required")
    sources = sorted(grouped)
    matrix = np.empty((len(sources), len(CELLS), len(metrics)), dtype=np.float64)
    for i, source in enumerate(sources):
        for j, cell in enumerate(CELLS):
            for k, metric in enumerate(metrics):
                values = [row["cells"][cell][metric] for row in grouped[source]]
                need(all(type(v) in (bool, int, float) and math.isfinite(v) for v in values), "finite_cluster_metric_required")
                scale = 100. if metric in ("raw_accuracy", "parser_valid", "option_accuracy") else 1.
                matrix[i, j, k] = scale * sum(values) / len(values)
    return sources, matrix


def interval(values, point):
    import numpy as np

    low, high = [float(value) for value in np.quantile(values, [.025, .975])]
    return {"estimate": float(point), "source_paired95_interval": [low, high],
            "direction": "positive" if low > 0 else "negative" if high < 0 else "unresolved"}


def paired_statistics(rows, *, replicates=4000, seed=23):
    import numpy as np

    need(type(replicates) is int and replicates > 0 and type(seed) is int, "fixed_positive_bootstrap_required")
    sources, matrix = source_matrix(rows)
    point, rng = matrix.mean(axis=0), np.random.default_rng(seed)
    samples = []
    for offset in range(0, replicates, 128):
        indices = rng.integers(0, len(sources), size=(min(128, replicates - offset), len(sources)))
        samples.append(matrix[indices].mean(axis=1))
    draws = np.concatenate(samples, axis=0)
    cells = {cell: {metric: float(point[j, k]) for k, metric in enumerate(METRICS)} for j, cell in enumerate(CELLS)}
    contrasts = {}
    for name, weights in CONTRASTS.items():
        w = np.asarray(weights, dtype=np.float64)
        metrics = {}
        for k, metric in enumerate(METRICS):
            sign = -1. if metric in ("option_normalized_gold_nll", "teacher_answer_eos_nll") else 1.
            metrics[metric] = interval(sign * (draws[:, :, k] @ w), sign * (point[:, k] @ w))
        contrasts[name] = metrics
    costs = {}
    for arm, full, drop in (("capacity", 0, 2), ("protected", 1, 3)):
        costs[arm] = {
            "NLL_increase_full_to_restricted": interval(draws[:, drop, 0] - draws[:, full, 0], point[drop, 0] - point[full, 0]),
            "accuracy_loss_pp_full_to_restricted": interval(draws[:, full, 1] - draws[:, drop, 1], point[full, 1] - point[drop, 1]),
        }
    absolute = interval(draws[:, 0, 0] - draws[:, 3, 0], point[0, 0] - point[3, 0])
    return {"questions": len(rows), "source_groups": len(sources), "cell_order": list(CELLS),
        "estimand": "Mean questions within source_group, then equal mean across source_groups",
        "bootstrap": {"replicates": replicates, "seed": seed, "generator": "numpy.default_rng/PCG64",
            "shared_source_draws_all_cells_and_metrics": True, "interval": "paired source percentile95",
            "three_primary_contrasts": list(CONTRASTS), "multiplicity_adjusted": False,
            "secondary_accuracy_validity_teacher_NLL_descriptive": True},
        "cell_source_means": cells, "higher_is_better_contrasts": contrasts,
        "absolute_restriction_cost_positive_is_worse": costs,
        "protected_restricted_vs_capacity_full_NLL_benefit": absolute,
        "relative_gap_alone_is_method_success": False,
        "zero_crossing_is_not_equivalence": True}


def resource_summary(rows):
    import numpy as np

    result = {}
    for cell in CELLS:
        measurements = {}
        for key in RESOURCE_FIELDS:
            values = [row["cells"][cell]["timing"][key] for row in rows]
            source_rows = [{"source_group": row["source_group"], "cells": {
                c: {key: row["cells"][c]["timing"][key]} for c in CELLS}} for row in rows]
            _, matrix = source_matrix(source_rows, (key,))
            j = CELLS.index(cell)
            measurements[key] = {"equal_source_mean": float(matrix[:, j, 0].mean()),
                "question_P50": float(np.quantile(values, .5)), "question_P95": float(np.quantile(values, .95))}
        for key in ("prefill_tokens", "retained_KV_tokens_before_question", "dropped_visual_tokens",
                    "KV_bytes_before_question_before_pruning", "KV_bytes_before_question_after_pruning"):
            values = [row["cells"][cell]["history_attention"][key] for row in rows]
            measurements[key] = {"question_mean": float(np.mean(values)), "minimum": min(values), "maximum": max(values)}
        result[cell] = measurements
    return {"cells": result, "sample_features_seconds_is_shared_preparation_repeated_in_cell_metadata": True,
        "sum_repeated_sample_preparation_as_extra_compute": False,
        "complete_ingestion_prefill_cost_remains": True, "constant_memory_streaming_claim": False}


def score(config_path, root):
    config, run, rows, units_sha = load_complete(config_path, root)
    all_results = paired_statistics(rows)
    families = {}
    for family in ("general", "temporal"):
        selected = [row for row in rows if row["mixture_family"] == family]
        if selected:
            families[family] = paired_statistics(selected)
    return {"schema": "trace-history-attention-2x2-dev-report-v1", "complete": True, "quality_scored": True,
        "engineering_only": False, "config_sha256": sha(config_path), "run": run["id"],
        "run_sha256": sha(Path(root) / "run.json"), "scorer_sha256": sha(__file__), "units_sha256": units_sha,
        "dev_manifest_sha256": config["dev_manifest_sha256"], "questions_per_cell": 512,
        "all_four_cells_complete_before_quality_read": True, "overall": all_results,
        "family_proxy_only": families,
        "dependency_strata": {"status": "unknown", "questions": 512,
            "reason": "No prospectively pinned reliable evidence-dependence annotations; general/temporal are proxies"},
        "current_perception_noninferiority": {
            "prospective_margin_pp": config["analysis"]["perception_working_noninferiority_margin_pp"],
            "estimable": False, "reason": "No reliable pinned current-perception labels; family is not a substitute"},
        "resources": resource_summary(rows),
        "interpretation": [
            "Primary NLL effects use -NLL, so positive means lower gold-choice NLL for Protected.",
            "Raw accuracy is strict unforced greedy A-E parsing; invalid responses remain incorrect.",
            "Option-argmax accuracy is a constrained diagnostic, not the raw accuracy or official QA score.",
            "A relative interaction caused by Capacity collapsing does not establish useful absolute Protected performance.",
            "This frozen-checkpoint intervention is a dev headroom diagnostic, not trained architecture success.",
            "Historical text, native GDN states and history-conditioned retained KV still carry history.",
            "No automatic new long training or benchmark selection follows this report."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = score(args.config, args.root)
    raw = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        need(args.out.read_text() == raw, "immutable_complete_dev_report_changed")
    else:
        temporary = args.out.with_name(args.out.name + ".partial")
        temporary.write_text(raw)
        temporary.replace(args.out)
    print(json.dumps({"complete": True, "questions_per_cell": 512,
                      "source_groups": result["overall"]["source_groups"], "report_sha256": sha(args.out)}), flush=True)


if __name__ == "__main__":
    main()
