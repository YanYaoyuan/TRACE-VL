"""Complete-only midpoint/final source-paired scoring for NEW history training.

All four cells must contain the same frozen128/512 development IDs. The three
primary contrasts are full P-C, restricted P-C, and their interaction on -NLL.
No quality-dependent checkpoint selection or automatic training stop is made.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import subprocess

COMMON_PATH = Path(__file__).resolve().with_name("score_history_channel.py")
SPEC = importlib.util.spec_from_file_location("history_training_statistics", COMMON_PATH)
COMMON = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMMON)
ARMS, CELLS = COMMON.ARMS, COMMON.CELLS
need, read, sha, digest = COMMON.need, COMMON.read, COMMON.sha, COMMON.digest
TOKEN_FIELDS = ("prefix_tokens", "native_dense_prefix_tokens", "native_dense_visual_tokens",
                "emitted_visual_tokens", "question_suffix_tokens", "teacher_total_LM_input_tokens",
                "raw_greedy_total_LM_input_tokens")


def selected_manifest(config, root, update):
    t = config["training"]
    need(sha(t["dev_manifest"]) == t["dev_manifest_sha256"], "frozen512_manifest_changed")
    rows = [json.loads(line) for line in Path(t["dev_manifest"]).read_text().splitlines() if line.strip()]
    need(len(rows) == len({row["id"] for row in rows}) == 512, "all512_frozen_unique_dev_records_required")
    if update == 1024:
        return sorted(rows, key=lambda row: row["id"]), None
    receipt_path = Path(root) / "private/midpoint-128-IDs.json"
    selection = read(receipt_path)
    need(selection.get("questions") == 128 and selection.get("general") == selection.get("temporal") == 64
         and selection.get("seed") == 23 and selection.get("selection_uses_labels_or_correctness") is False
         and selection.get("dev_manifest_sha256") == t["dev_manifest_sha256"],
         "prospective_label_blind_balanced128_selection_required")
    expected = []
    for family in ("general", "temporal"):
        groups = {}
        for row in rows:
            if row["mixture_family"] == family:
                groups.setdefault(row["source_group"], []).append(row)
        sources = sorted(groups, key=lambda source: digest([23, source]))
        for values in groups.values():
            values.sort(key=lambda row: digest([23, row["id"]]))
        chosen, offset = [], 0
        while len(chosen) < 64:
            before = len(chosen)
            for source in sources:
                if offset < len(groups[source]):
                    chosen.append(groups[source][offset]["id"])
                    if len(chosen) == 64:
                        break
            need(len(chosen) > before, "insufficient_family_rows_for_balanced128")
            offset += 1
        expected.extend(chosen)
    need(selection.get("ids") == sorted(expected) and len(set(expected)) == 128,
         "midpoint_selection_differs_from_prospective_source_roundrobin")
    selected = set(expected)
    return sorted([row for row in rows if row["id"] in selected], key=lambda row: row["id"]), sha(receipt_path)


def load_complete(config_path, training_root, update, root):
    config_path, training_root, root = Path(config_path), Path(training_root), Path(root)
    config, run = read(config_path), read(root / "run.json")
    need(config.get("schema") == "trace-history-channel-training-v1"
         and config.get("protocol") == "trace-history-channel-joint-QA-v1"
         and Path(config["run_root"]).resolve() == training_root.resolve()
         and update in (256, 512, 768, 1024), "new_history_training_checkpoint_binding_required")
    manifest, selection_sha = selected_manifest(config, training_root, update)
    ids = [row["id"] for row in manifest]
    n = 512 if update == 1024 else 128
    need(len(ids) == n and run.get("schema") == "trace-history-training-2x2-dev-v1"
         and run.get("id") == digest({k: v for k, v in run.items() if k != "id"})
         and run.get("training_root") == str(training_root.resolve())
         and run.get("checkpoint_update") == update and run.get("subset_count") == n
         and run.get("questions_per_cell") == n and run.get("ids") == ids
         and run.get("selected_ids_sha256") == digest(ids)
         and run.get("selection_receipt_sha256") == selection_sha
         and run.get("config_sha256") == sha(config_path)
         and run.get("core_sha256") == config["history_core"]["sha256"]
         and run.get("engineering_only") is False and run.get("quality_scored") is True
         and run.get("source_group_by_id") == {row["id"]: row["source_group"] for row in manifest},
         "complete_new_run_evaluation_identity_required")
    # Coverage is inspected before loading any prediction or NLL values.
    paths = COMMON.require_coverage(root, ids)
    paired = read(training_root / ("paired-update" + str(update) + "-audit.json"))
    need(paired.get("complete") is True and paired.get("passed") is True
         and paired.get("target_update") == update and paired.get("config_sha256") == sha(config_path)
         and paired.get("same_actual_ID_order") is True, "both_matched_training_prefixes_required")
    for arm in ARMS:
        checkpoint = training_root / "train" / arm / ("checkpoint-" + format(update, "06d"))
        cp, training_run = read(checkpoint / "complete.json"), read(checkpoint.parent / "run.json")
        info = run["checkpoints"][arm]
        need(training_run.get("protocol") == config["protocol"]
             and training_run.get("protected_state_arm") == arm
             and training_run.get("protocol_sha256") == sha(config_path)
             and training_run.get("id") == digest({k: v for k, v in training_run.items() if k != "id"})
             and cp.get("run") == training_run["id"] and cp.get("update") == update
             and info.get("path") == str(checkpoint)
             and info.get("complete_sha256") == sha(checkpoint / "complete.json") == paired["arms"][arm]["complete_sha256"]
             and info.get("adapter_sha256") == cp["adapter_sha256"]
             and info.get("training_run") == training_run["id"] == paired["arms"][arm]["run"],
             "same_update_new_checkpoint_or_paired_audit_changed")
    result, hashes = [], {}
    for record in manifest:
        qid, count, gold = record["id"], len(record["options"]), record["answer"]
        source, family = record["source_group"], record["mixture_family"]
        need(isinstance(source, str) and source and family in ("general", "temporal")
             and type(gold) is int and 0 <= gold < count <= 5, "frozen_MC_labels_and_source_required")
        row = {"id": qid, "source_group": source, "mixture_family": family, "cells": {}}
        observations, tokens, prefill = [], [], []
        for cell in CELLS:
            arm, policy = cell.split("/")
            path, unit = paths[cell][qid], read(paths[cell][qid])
            predicted = COMMON.raw_letter(unit.get("raw_response"), count)
            need(unit.get("run") == run["id"] and unit.get("id") == qid
                 and unit.get("source_group") == source and unit.get("arm") == arm and unit.get("policy") == policy
                 and unit.get("gold") == gold and type(unit.get("gold")) is int
                 and unit.get("options_count") == count and unit.get("mixture_family") == family
                 and unit.get("engineering_only") is False
                 and unit.get("checkpoint_complete_sha256") == run["checkpoints"][arm]["complete_sha256"]
                 and unit.get("config_sha256") == sha(config_path)
                 and unit.get("core_sha256") == config["history_core"]["sha256"], "new_complete_unit_identity_differs")
            need(unit.get("raw_prediction") == predicted
                 and (unit["raw_prediction"] is None or type(unit["raw_prediction"]) is int)
                 and type(unit.get("parser_valid")) is bool and unit["parser_valid"] == (predicted is not None)
                 and type(unit.get("raw_accuracy")) is bool and unit["raw_accuracy"] == (predicted == gold),
                 "raw_unforced_parser_or_correctness_differs")
            letters, logits = unit.get("option_token_ids", []), unit.get("option_logits", [])
            need(len(letters) == len(set(letters)) == len(logits) == count
                 and all(type(t) is int and t >= 0 for t in letters)
                 and all(type(value) in (int, float) and math.isfinite(value) for value in logits),
                 "distinct_single_token_choices_and_saved_finite_logits_required")
            maximum = max(logits)
            recomputed = maximum + math.log(sum(math.exp(value - maximum) for value in logits)) - logits[gold]
            need(COMMON.finite_nonnegative(unit.get("option_normalized_gold_nll"))
                 and abs(unit["option_normalized_gold_nll"] - recomputed) <= 2e-5
                 and COMMON.finite_nonnegative(unit.get("teacher_answer_eos_nll"))
                 and type(unit.get("option_prediction")) is int
                 and unit["option_prediction"] == max(range(count), key=lambda i: logits[i])
                 and type(unit.get("option_accuracy")) is bool
                 and unit["option_accuracy"] == (unit["option_prediction"] == gold),
                 "choice_normalized_NLL_or_constrained_diagnostic_differs")
            need(all(COMMON.finite_nonnegative(unit.get("timing", {}).get(key)) for key in COMMON.RESOURCE_FIELDS),
                 "actual_finite_resource_measurements_required")
            COMMON.validate_audit(unit, policy)
            architecture = unit.get("architecture", {})
            need(all(type(architecture.get(key)) is int and architecture[key] > 0 for key in TOKEN_FIELDS)
                 and architecture["prefix_tokens"] == unit["history_attention"]["prefill_tokens"] + architecture["question_suffix_tokens"]
                 and architecture["native_dense_prefix_tokens"] - architecture["prefix_tokens"]
                     == architecture["native_dense_visual_tokens"] - architecture["emitted_visual_tokens"]
                 and architecture["teacher_total_LM_input_tokens"] == architecture["prefix_tokens"] + unit["teacher_answer_tokens"] - 1,
                 "actual_positive_LM_token_counts_required")
            observation = unit.get("observation", {})
            need(observation.get("frame_indices") and observation.get("frame_times")
                 and observation.get("decoded_rgb_sha256"), "actual_decoded_frame_audit_required")
            row["cells"][cell] = unit
            observations.append(observation)
            tokens.append(letters)
            prefill.append(unit["history_attention"]["prefill_tokens"])
            hashes[cell + "/" + path.name] = sha(path)
        need(all(value == observations[0] for value in observations)
             and all(value == tokens[0] for value in tokens) and len(set(prefill)) == 1,
             "paired_cells_must_share_actual_frames_input_and_original_MRoPE_geometry")
        result.append(row)
    return config, run, result, digest(hashes)


def resources(rows):
    result = COMMON.resource_summary(rows)
    token_rows = [{"source_group": row["source_group"], "cells": {
        cell: {key: row["cells"][cell]["architecture"][key] for key in TOKEN_FIELDS} for cell in CELLS}}
        for row in rows]
    _, matrix = COMMON.source_matrix(token_rows, TOKEN_FIELDS)
    for i, cell in enumerate(CELLS):
        for j, key in enumerate(TOKEN_FIELDS):
            values = [row["cells"][cell]["architecture"][key] for row in rows]
            result["cells"][cell][key] = {"equal_source_mean": float(matrix[:, i, j].mean()),
                                          "minimum": min(values), "maximum": max(values)}
    result["raw_and_teacher_prefix_computations_are_separate"] = True
    return result


def score(config, training_root, update, root):
    config_value, run, rows, units_sha = load_complete(config, training_root, update, root)
    overall = COMMON.paired_statistics(rows, replicates=4000, seed=23)
    families = {family: COMMON.paired_statistics([row for row in rows if row["mixture_family"] == family])
                for family in ("general", "temporal")}
    return {"schema": "trace-history-training-dev-report-v1", "complete": True, "quality_scored": True,
        "checkpoint_update": update, "questions_per_cell": len(rows), "training_config_sha256": sha(config),
        "run": run["id"], "run_sha256": sha(Path(root) / "run.json"), "units_sha256": units_sha,
        "scorer_sha256": sha(__file__), "statistics_helper_sha256": sha(COMMON_PATH),
        "all_four_cells_complete_before_quality_read": True, "overall": overall, "family_proxy_only": families,
        "dependency_strata": {"status": "unknown", "questions": len(rows),
            "reason": "No prospectively pinned reliable evidence-dependence annotations; family is only a proxy"},
        "current_perception_noninferiority": {"prospective_margin_pp": 2.0, "estimable": False,
            "reason": "No reliable current-perception labels; family is not a substitute"},
        "resources": resources(rows), "automatic_quality_stop": False,
        "automatic_checkpoint_selection": False, "OVO_partial_quality_read": False,
        "limitations": ["The same fixed128 development questions recur at midpoint checkpoints.",
            "Positive effects use -NLL; larger means lower option-normalized gold NLL for Protected.",
            "Three primary contrasts have unadjusted paired-source percentile95 intervals; secondary/family views are descriptive.",
            "A relative interaction caused only by Capacity collapsing is not a useful absolute model improvement.",
            "Raw accuracy is full-vocabulary greedy with strict unforced uppercase-letter parsing; option argmax is separate.",
            "Historical text, native GDN states and history-conditioned retained KV still carry history.",
            "This intervention does not establish bounded end-to-end memory or persistent streaming."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-config", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--update", required=True, type=int, choices=(256, 512, 768, 1024))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    need(re.fullmatch(r"[0-9a-f]{40}", args.source_commit), "pinned_evaluation_source_commit_required")
    for path in (Path(__file__).resolve(), COMMON_PATH):
        original = subprocess.check_output(["git", "-C", str(repo), "show",
            args.source_commit + ":" + str(path.relative_to(repo))], timeout=60)
        need(path.read_bytes() == original, "committed_scorer_dependency_changed")
    report = {**score(args.training_config, args.run_root, args.update, args.root), "source_commit": args.source_commit}
    raw = json.dumps(report, indent=2, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        need(args.out.read_text() == raw, "immutable_complete_new_training_report_changed")
    else:
        temporary = args.out.with_name(args.out.name + ".partial")
        temporary.write_text(raw)
        temporary.replace(args.out)
    print(json.dumps({"complete": True, "checkpoint_update": args.update,
        "questions_per_cell": report["questions_per_cell"], "source_groups": report["overall"]["source_groups"],
        "report_sha256": sha(args.out)}), flush=True)


if __name__ == "__main__":
    main()
