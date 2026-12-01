"""Standalone final-only CPU audit; no Torch/project/summarizer/model imports.

Uses saved raw option logits, independent parsing/logsumexp/bootstrap code,
immutable source/checkpoint/data hashes and live-load JSON tensor receipts.
Raw unit records and private source/row rank maps never leave A100.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import struct
import sys
import time


SUBJECTS = ("initial_full", "none", "unnormalized", "conserved")
ARMS = SUBJECTS[1:]
METRICS = ("gold_option_nll", "strict_correct", "choice_correct", "format_valid")
PAIRS = (("conserved", "none"), ("conserved", "unnormalized"), ("none", "initial_full"),
         ("unnormalized", "initial_full"), ("conserved", "initial_full"))
CATEGORIES = {"backward": ("EPM", "ASI", "HLD"), "realtime": ("OCR", "ACR", "ATR", "STU", "FPD", "OJR")}
EMPTY_SHA = hashlib.sha256(b"").hexdigest()
LEGACY_F256_RUN = "6e8e3dc0c567365a7d73a9ee89339cb6ff620c7a8473ba6dd6aa6720d07a8d0d"


def require(condition, code):
    if not condition:
        raise ValueError(code)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(value, *, ascii=False):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=ascii, allow_nan=False).encode()).hexdigest()


def write_new(path, value):
    path = Path(path)
    require(not path.exists(), "audit_output_already_exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def rows(path, split):
    result, ids = [], set()
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        require(type(item.get("id")) is str and item["id"] not in ids, "missing_or_duplicate_manifest_id")
        ids.add(item["id"])
        item["video"] = str((Path(path).parent / item["video"]).resolve())
        if item["split"] == split:
            require(type(item.get("answer")) is int and 0 <= item["answer"] < len(item["options"]), "invalid_frozen_mc_label")
            result.append(item)
    require(bool(result), "empty_manifest_population")
    return result


def checkpoint(folder, expected=None):
    marker = read(folder / "complete.json")
    if expected is not None:
        require(marker == expected, "fixed_checkpoint_receipt_changed")
    require(marker.get("files") and marker["update"] == 256, "not_fixed_final256")
    for name, expected_sha in marker["files"].items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts, "unsafe_checkpoint_member")
        require(sha(folder / relative) == expected_sha, "checkpoint_file_sha_mismatch")
    return marker


def metadata_gate(root, contract):
    status = read(root / "status.json")
    require(status.get("stage") == "completed", "wait_controller_not_complete")
    final_sha = sha(root / "final_report.json")
    require(status.get("final_report_sha256") == final_sha, "wait_controller_final_hash_mismatch")
    release, cfg = read(root / "release.json"), read(root / "protocol.json")
    require(release["id"] == contract["expected_release_id"]
            and digest({k: v for k, v in release.items() if k != "id"}, ascii=True) == release["id"], "release_id_mismatch")
    for name, expected_sha in release["files"].items():
        require(not Path(name).is_absolute() and ".." not in Path(name).parts, "unsafe_release_member")
        require(sha(root / name) == expected_sha, "frozen_runtime_source_mismatch")
    require(sha(root / "protocol.json") == contract["protocol_sha256"] and cfg["model_backend"] == "torch", "protocol_or_backend_changed")
    for name, key in (("train.jsonl", "manifest_sha256"), ("train-media-index.json", "media_index_sha256"),
                      ("schedule.json", "schedule_sha256"), ("qualification.json", "qualification_sha256")):
        require(sha(root / name) == contract["data_hashes"][key], "private_data_asset_changed")
    require(sha(Path(cfg["data"]["private_assets"]) / "complete.json")
            == contract["data_hashes"]["private_complete_sha256"], "private_materialization_receipt_changed")
    common = checkpoint(Path(cfg["common_initialization"]["checkpoint"]), contract["common_F256"])
    markers = {arm: checkpoint(root / "train" / arm / "checkpoint-000256") for arm in ARMS}
    complete = read(root / "all-eight-inference-complete.json")
    require(complete.get("complete") is True and complete.get("all_three_checkpoints_complete") is True, "global_population_marker_missing")
    for dataset, item in contract["datasets"].items():
        for subject in SUBJECTS:
            folder = root / "eval" / dataset / subject
            identity, report = read(folder / "run.json"), read(folder / "report.json")
            expected_files = {hashlib.sha256(qid.encode()).hexdigest() + ".json" for qid in identity["ids"]}
            actual = {path.name for path in (folder / "questions").glob("*.json")}
            require(len(identity["ids"]) == len(set(identity["ids"])) == item["questions"] and actual == expected_files, "eight_population_coverage_incomplete")
            require(report.get("completed") is True and report["n"] == item["questions"], "eight_final_reports_incomplete")
            saved = complete["populations"][dataset + "/" + subject]
            require(saved["run_sha256"] == sha(folder / "run.json") and saved["question_count"] == item["questions"], "population_marker_changed")
    return cfg, common, markers, final_sha


def training_audit(root, cfg, contract, markers):
    manifest = sorted(rows(root / "train.jsonl", "train"), key=lambda item: item["id"])
    require(len(manifest) == len({item["id"] for item in manifest}) == 4096, "train_population_not4096")
    require(Counter(item["mixture_family"] for item in manifest) == {"general": 2048, "temporal": 2048}, "curriculum_not_balanced")
    schedule = read(root / "schedule.json")
    require(len(schedule) == 256, "schedule_length_changed")
    require(len({qid for update in schedule for rank in update for qid in rank}) == 4096, "training_not_one_unique_pass")
    result, bindings = {}, []
    for arm in ARMS:
        folder = root / "train" / arm
        run, initial, marker = read(folder / "run.json"), read(folder / "initialization.json"), markers[arm]
        require(digest({k: v for k, v in run.items() if k != "id"}, ascii=True) == run["id"], "training_run_self_hash_changed")
        require(run["id"] == marker["run"] == initial["run"]
                and run["ids"] == [item["id"] for item in manifest], "training_checkpoint_population_binding_changed")
        settings = run["config"]
        required = {"native_calibration": arm, "native_backend": "torch", "updates": 256, "accumulation": 4,
                    "microbatch_size": 1, "seed": 17, "rank": 8, "lr": 2e-5, "calibration_lr_factor": 50.,
                    "steps": 64, "recent_dense_steps": 2, "native_prefix": "all", "pool_grid": [4, 4]}
        require(all(settings.get(k) == v for k, v in required.items()) and run["world_size"] == 4, "training_recipe_changed")
        require(all(run["initial_checkpoint"].get(k) == contract["common_F256"][k] for k in ("run", "update", "adapter_sha256")), "parent_not_common_F256")
        require(initial["lora_sha256"] == contract["common_F256"]["adapter_sha256"]
                and initial["calibration_initialization"]["parent_lora_exact"]
                and initial["calibration_initialization"]["fresh_optimizer"], "initializer_not_exact_or_fresh")
        require(run["model_backend"]["policy"] == "hf-torch-reference-v1"
                and len(run["model_backend"]["providers"]) == 4
                and all(not v["optimized_vendor"] for v in run["model_backend"]["providers"].values()), "not_four_torch_providers")
        for name, expected_sha in run["code"].items():
            require(sha(root / "source/src/trace_vl/core_vlm" / name) == expected_sha, "executed_training_code_changed")
        metrics = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines() if line.strip()]
        require(len(metrics) == 256, "training_updates_not256")
        for update, entry in enumerate(metrics):
            lr = 2e-5 * (.1 + .45 * (1 + math.cos(math.pi * update / 255)))
            require(entry["update"] == update + 1 and entry["question_ids_by_rank"] == schedule[update]
                    and entry["effective_batch_size"] == 16, "training_schedule_or_global_batch_changed")
            require(math.isclose(entry["lr"], lr, rel_tol=1e-10, abs_tol=1e-14)
                    and math.isclose(entry["calibration_learning_rate"], 0. if arm == "none" else lr * 50., rel_tol=1e-10, abs_tol=1e-14), "learning_rates_changed")
        groups = marker["parameter_groups"]
        require(groups["temporal"]["parameters"] == 0
                and groups["calibration"]["parameters"] == (0 if arm == "none" else 65792), "parameter_budget_changed")
        require(groups["lora"]["sha256"] != initial["lora_sha256"], "LoRA_unchanged")
        if arm != "none":
            require(groups["calibration"]["sha256"] != initial["parameter_groups"]["calibration"]["sha256"]
                    and any(entry["calibration_parameter_update_l2"] > 0 for entry in metrics), "calibration_unchanged")
        bindings.append((run["model"], run["videos"], run["model_backend"], run["native_observation_binding"], run["code"]))
        result[arm] = {"passed": True, "checkpoint_file_hashes_verified": True, "updates": 256,
                       "qa_presentations": 4096, "initial_lora_sha256": initial["lora_sha256"],
                       "final_parameter_digest": marker["adapter_sha256"], "parameter_groups": groups,
                       "metrics_sha256": sha(folder / "metrics.jsonl"), "training_run_sha256": sha(folder / "run.json")}
    require(all(value == bindings[0] for value in bindings), "three_arm_data_source_or_backend_not_matched")
    require(read(root / "train/unnormalized/initialization.json")["parameter_groups"]["calibration"]
            == read(root / "train/conserved/initialization.json")["parameter_groups"]["calibration"], "calibrator_initial_states_not_matched")
    return result


def metric_from_logits(row, unit, atol, rtol):
    values = unit["option_logits"]
    require(len(values) == len(row["options"]) and all(type(x) in (int, float) and math.isfinite(x) for x in values), "invalid_raw_option_logits")
    require(all(struct.unpack("f", struct.pack("f", float(x)))[0] == x for x in values), "raw_option_logits_not_exact_float32_values")
    maximum = max(values)
    log_normalizer = maximum + math.log(math.fsum(math.exp(value - maximum) for value in values))
    log_probs = [value - log_normalizer for value in values]
    nll = -log_probs[row["answer"]]
    choice = max(range(len(values)), key=values.__getitem__)
    require(choice == unit["choice"] and math.isclose(nll, unit["gold_option_nll"], abs_tol=atol, rel_tol=rtol), "saved_choice_or_NLL_not_from_raw_logits")
    require(len(unit["option_log_probs"]) == len(values)
            and all(math.isclose(a, b, abs_tol=atol, rel_tol=rtol) for a, b in zip(log_probs, unit["option_log_probs"], strict=True)), "saved_option_log_probs_differ")
    parsed = re.fullmatch(r"\s*([A-Z])[.)]?\s*", unit["answer"])
    index = ord(parsed[1]) - 65 if parsed else None
    valid = index is not None and 0 <= index < len(values)
    return {"gold_option_nll": nll, "strict_correct": int(valid and index == row["answer"]),
            "choice_correct": int(choice == row["answer"]), "format_valid": int(valid)}


def loaded_tensor_receipt(loaded, marker):
    groups = marker.get("parameter_groups")
    if groups is None:
        require(marker.get("run") == LEGACY_F256_RUN and marker.get("update") == 256
                and loaded.get("added_parameters") == 0, "missing_groups_not_legacy_initial_F256")
        lora_sha, calibration_sha = marker["adapter_sha256"], EMPTY_SHA
    else:
        lora_sha = groups["lora"]["sha256"]
        calibration_sha = groups["calibration"]["sha256"]
    require(loaded["exact_checkpoint_copy"] is True and loaded["parameter_sha256"] == marker["adapter_sha256"]
            and loaded["lora_sha256"] == lora_sha and loaded["calibration_sha256"] == calibration_sha,
            "live_loaded_tensor_receipt_differs_from_fixed_checkpoint")


def generation_audit(row, unit, identity, marker, tokenizer, observation_reference):
    require(unit["run"] == identity["id"] and unit["id"] == row["id"] and unit["video"] == row["video"], "unit_identity_changed")
    require(unit["source_group"] == row.get("source_group", row["video"]), "unit_source_cluster_changed")
    generation, architecture, observation = unit["generation"], unit["architecture"], unit["observation"]
    require(observation == observation_reference, "input_differs_from_original_frozen_T2_observation")
    times = [float(t) for pair in observation["frame_times"] for t in pair]
    indices = observation["frame_indices"]
    require(4 <= len(indices) <= 128 and len(indices) % 2 == 0 and len(set(indices)) == len(indices)
            and indices == sorted(indices) and len(times) == len(indices)
            and all(math.isfinite(t) and t >= 0 for t in times)
            and all(a < b for a, b in zip(times, times[1:]))
            and times[-1] <= observation["query_time"], "noncausal_or_repeated_observation")
    if row.get("query_time") is not None:
        require(observation["query_time"] == float(row["query_time"]), "query_time_shifted")
    bounds = row.get("observation", {})
    require(times[0] >= float(bounds.get("start", 0.)), "observation_start_cropped")
    if bounds.get("end", "video_end") != "video_end":
        require(times[-1] <= float(bounds["end"]), "observation_end_exceeded")
    context = architecture["calibration_context"]
    prefix, prefill, start = context["prefix_tokens"], context["prefill_tokens"], context["query_start"]
    history = len(indices) // 2 - 2
    intervals = tuple(tuple(float(t) for t in pair) for pair in observation["frame_times"][:history])
    question = row["question"] + "\n" + "\n".join(f"{chr(65+i)}. {option}" for i, option in enumerate(row["options"])) + "\nAnswer with the option letter only."
    query_ids = tokenizer.encode(question, add_special_tokens=False).ids
    require(architecture["source_query_sha256"] == digest([row["question"], row["options"]])
            and context["query_token_ids_sha256"] == digest(query_ids, ascii=True), "source_question_or_query_token_hash_changed")
    require(prefill == prefix - 1 and prefix == architecture["prefix_tokens"]
            and context["historical_blocks"] == history and context["cutoff"] == observation["query_time"]
            and 16 * history <= start < prefill and prefill - start >= len(query_ids) - 1,
            "native_history_or_query_suffix_dimensions_changed")
    masks = ((False,) * start + (True,) * (prefill - start),)
    require(context["active_query_mask_sha256"] == digest(masks, ascii=True)
            and context["intervals_sha256"] == digest((intervals,), ascii=True)
            and context["explicit_per_call"] is True and context["decode_query_active"] is True
            and context["carried_lm_state"] is False, "generation_context_not_explicit_or_causal")
    require(generation["calibration_context"] == context and generation["response"] == unit["answer"]
            and generation["token_ids"] == unit["token_ids"] and generation["max_new_tokens"] == 8,
            "generation_payload_changed")
    ids = generation["token_ids"]
    require(type(ids) is list and all(type(value) is int and value >= 0 for value in ids)
            and len(ids) <= 8 and generation["predicted_tokens"] == len(ids) + int(generation["eos"]), "greedy_token_count_changed")
    first = ids[0] if ids else generation["stop_token_id"]
    require(first == unit["first_vocab_argmax"], "first_raw_greedy_token_differs_from_saved_vocab_argmax")
    if generation["eos"]:
        require(generation["stop_reason"] == "eos" and generation["truncated"] is False and type(generation["stop_token_id"]) is int, "EOS_contract_changed")
    else:
        require(generation["stop_reason"] == "max_new_tokens" and generation["truncated"] is True
                and generation["stop_token_id"] is None and len(ids) == 8, "truncation_contract_changed")
    require(tokenizer.decode(ids, skip_special_tokens=True) == unit["answer"], "raw_tokens_do_not_decode_to_saved_response")
    loaded_tensor_receipt(unit["loaded_parameters"], marker)
    require(unit["timing"]["vision_cache_hit"] == 1 and unit["timing"]["vision_cache_write"] == 0, "evaluation_was_not_preexisting_cache_read_only")


def aggregate(rows_by_id, metrics):
    def mean(items):
        n = len(items)
        return {"n": n, "strict_accuracy": sum(item["strict_correct"] for item in items) / n,
                "option_accuracy": sum(item["choice_correct"] for item in items) / n,
                "format_valid_fraction": sum(item["format_valid"] for item in items) / n,
                "gold_option_nll": math.fsum(item["gold_option_nll"] for item in items) / n}
    tasks = {}
    for qid, item in metrics.items():
        tasks.setdefault(rows_by_id[qid].get("task", "unspecified"), []).append(item)
    by_task = {name: mean(items) for name, items in sorted(tasks.items())}
    macros = {}
    for category, names in CATEGORIES.items():
        present = [by_task[name] for name in names if name in by_task]
        if present:
            macros[category] = {key: statistics.mean(item[key] for item in present)
                                for key in ("strict_accuracy", "option_accuracy", "gold_option_nll")}
    return {**mean(list(metrics.values())), "by_task": by_task, "ovo_available_category_macros": macros}


def percentile(sorted_values, quantile):
    position = (len(sorted_values) - 1) * quantile
    low = math.floor(position)
    high = math.ceil(position)
    return sorted_values[low] + (position - low) * (sorted_values[high] - sorted_values[low])


def clustered_statistics(population, metrics, samples=4000, seed=23):
    import numpy as np

    labels = sorted({row.get("source_group", row["video"]) for row in population})
    rank = {label: index for index, label in enumerate(labels)}
    grouped = [[] for _ in labels]
    for row in population:
        grouped[rank[row.get("source_group", row["video"])]].append(row["id"])
    sufficient = []
    for index, qids in enumerate(grouped):
        sufficient.append({"source_rank": index, "question_count": len(qids), "subjects": {
            subject: {metric: math.fsum(metrics[subject][qid][metric] for qid in qids) for metric in METRICS}
            for subject in SUBJECTS}})
    rng = np.random.default_rng(seed)
    draws = [np.bincount(rng.integers(0, len(labels), size=len(labels)), minlength=len(labels)).tolist() for _ in range(samples)]
    output = {}
    for left, right in PAIRS:
        pair = {}
        for metric, scale, name in (("gold_option_nll", 1., "nll"), ("strict_correct", 100., "strict_accuracy_pp"),
                                    ("choice_correct", 100., "option_accuracy_pp")):
            differences = [item["subjects"][left][metric] - item["subjects"][right][metric] for item in sufficient]
            point = scale * math.fsum(differences) / len(population)
            values = []
            for counts in draws:
                numerator = math.fsum(count * value for count, value in zip(counts, differences, strict=True))
                denominator = sum(count * item["question_count"] for count, item in zip(counts, sufficient, strict=True))
                values.append(scale * numerator / denominator)
            values.sort()
            pair[name] = {"n": len(population), "source_clusters": len(labels), "delta_left_minus_right": point,
                          "ci95": [percentile(values, .025), percentile(values, .975)] if len(labels) > 1 else None,
                          "bootstrap_samples": samples, "seed": seed}
        output[left + "_minus_" + right] = pair
    private = {"source_labels_in_bootstrap_order": labels,
               "rows": [{"id": row["id"], "row_rank": index,
                         "source_rank": rank[row.get("source_group", row["video"])]} for index, row in enumerate(population)]}
    return output, sufficient, private


def numeric_equal(actual, expected, tolerance):
    if isinstance(actual, dict):
        require(isinstance(expected, dict) and actual.keys() <= expected.keys(), "saved_summary_fields_missing")
        for key, value in actual.items():
            numeric_equal(value, expected[key], tolerance)
    elif isinstance(actual, list):
        require(isinstance(expected, list) and len(actual) == len(expected), "saved_summary_array_shape_changed")
        for a, b in zip(actual, expected, strict=True):
            numeric_equal(a, b, tolerance)
    elif type(actual) in (int, float):
        require(type(expected) in (int, float) and math.isclose(actual, expected, abs_tol=tolerance, rel_tol=0.), "independent_numeric_summary_mismatch")
    else:
        require(actual == expected, "independent_summary_value_mismatch")


def audit(root, contract):
    cfg, common, markers, final_hash = metadata_gate(root, contract)
    original = read(root / "final_report.json")
    training = training_audit(root, cfg, contract, markers)
    from tokenizers import Tokenizer

    require("torch" not in sys.modules, "audit_must_not_import_Torch")
    model = Path(cfg["model"])
    common_run = read(Path(cfg["common_initialization"]["checkpoint"]).parent / "run.json")
    for name, fingerprint in common_run["model"].items():
        require(sha(model / name) == fingerprint, "base_model_file_changed")
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    require(sha(cfg["evaluation"]["media_index"]) == contract["eval_media_index_sha256"], "frozen_eval_media_index_changed")
    results, derivative, private = {}, {}, {}
    primary = {}
    cross_backend = None
    for dataset, item in contract["datasets"].items():
        path = Path(cfg["evaluation"]["datasets"][dataset]["manifest"])
        require(sha(path) == item["sha256"], "frozen_evaluation_manifest_changed")
        population = rows(path, "val")
        require(len(population) == item["questions"], "evaluation_manifest_count_changed")
        by_id = {row["id"]: row for row in population}
        reference_root = Path(cfg["evaluation"]["shared_eval_root"]) / "eval" / dataset / "pair"
        reference_run = read(reference_root / "run.json")
        references = {unit["id"]: unit for unit in (json.loads(line) for line in (reference_root / "predictions.jsonl").read_text().splitlines() if line.strip())}
        require(set(references) == set(by_id), "old_T2_observation_population_changed")
        metrics, unit_maps, scores, evidence = {}, {}, {}, {}
        for subject in SUBJECTS:
            folder = root / "eval" / dataset / subject
            identity, saved = read(folder / "run.json"), read(folder / "report.json")
            require(digest({k: v for k, v in identity.items() if k != "id"}) == identity["id"], "evaluation_run_self_hash_changed")
            require(identity["manifest_sha256"] == item["sha256"] and set(identity["ids"]) == set(by_id)
                    and identity["config"]["subject"] == subject and identity["config"]["backend"] == "torch"
                    and identity["common_full_checkpoint"] == common, "evaluation_subject_or_parent_changed")
            for name, fingerprint in identity["code"].items():
                require(sha(root / "source/src/trace_vl/core_vlm" / name) == fingerprint, "evaluation_executed_source_changed")
            if cross_backend is None:
                cross_backend = identity["runtime_backend"]
            require(identity["runtime_backend"] == cross_backend, "eight_evaluation_backends_differ")
            producer = identity["feature_cache_producer"]
            require(producer["reference_run"] == reference_run["id"]
                    and producer["reference_run_sha256"] == sha(reference_root / "run.json")
                    and producer["reference_predictions_sha256"] == sha(reference_root / "predictions.jsonl")
                    and producer["preexisting_entries_only"] is True, "frozen_feature_producer_binding_changed")
            units = [json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines() if line.strip()]
            found = {unit["id"]: unit for unit in units}
            require(len(units) == len(found) == len(by_id) and found.keys() == by_id.keys(), "raw_prediction_coverage_changed")
            expected_marker = common if subject == "initial_full" else markers[subject]
            require(identity["checkpoint"] == expected_marker, "evaluation_not_fixed_checkpoint")
            metrics[subject] = {}
            for qid, row in by_id.items():
                unit = found[qid]
                require(unit == read(folder / "questions" / (hashlib.sha256(qid.encode()).hexdigest() + ".json")), "prediction_consolidation_differs_from_atomic_unit")
                generation_audit(row, unit, identity, expected_marker, tokenizer, references[qid]["observation"])
                metrics[subject][qid] = metric_from_logits(row, unit, contract["numerical_tolerances"]["saved_nll_atol"], contract["numerical_tolerances"]["saved_nll_rtol"])
            scores[subject] = aggregate(by_id, metrics[subject])
            numeric_equal(scores[subject], saved, contract["numerical_tolerances"]["point_and_ci_atol"])
            numeric_equal(scores[subject], original["results"][dataset]["scores"][subject], contract["numerical_tolerances"]["point_and_ci_atol"])
            unit_maps[subject] = found
            evidence[subject] = {"run_sha256": sha(folder / "run.json"), "raw_predictions_sha256": sha(folder / "predictions.jsonl"),
                                 "report_sha256": sha(folder / "report.json"), "units_checked": len(found)}
        for qid in by_id:
            for key in ("observation", "vision_cache_external_producer"):
                require(len({digest(unit_maps[s][qid][key]) for s in SUBJECTS}) == 1, "cross_subject_observation_or_external_cache_provenance_changed")
            require(len({digest(unit_maps[s][qid]["architecture"]["calibration_context"], ascii=True) for s in SUBJECTS}) == 1, "cross_subject_source_query_context_changed")
        comparisons, sufficient, ranks = clustered_statistics(population, metrics,
            contract["bootstrap"]["samples"], contract["bootstrap"]["seed"])
        numeric_equal(comparisons, original["results"][dataset]["paired_source_cluster"], contract["numerical_tolerances"]["point_and_ci_atol"])
        if dataset == "nextqa":
            primary = {name: comparisons[name]["nll"] for name in ("conserved_minus_none", "conserved_minus_unnormalized")}
        results[dataset] = {"scores": scores, "paired_source_cluster": comparisons, "evidence": evidence}
        derivative[dataset] = {"question_count": len(population), "source_cluster_count": len(sufficient),
                               "cluster_order": "contiguous ranks replace frozen lexicographic source order; labels withheld",
                               "cluster_sufficient_statistics": sufficient}
        private[dataset] = ranks
    passed_primary = all(item["ci95"] is not None and item["ci95"][1] < 0 for item in primary.values())
    require(len(primary) == 2 and original["primary"]["passed"] == passed_primary, "joint_primary_decision_mismatch")
    for key, value in primary.items():
        numeric_equal(value, original["primary"]["comparisons"][key], contract["numerical_tolerances"]["point_and_ci_atol"])
    require(sha(root / "final_report.json") == final_hash and read(root / "status.json")["final_report_sha256"] == final_hash,
            "final_controller_report_changed_during_audit")
    report = {"complete": True, "passed": True, "release_id": contract["expected_release_id"],
              "controller_report_sha256": final_hash, "contract_sha256": digest(contract, ascii=True),
              "auditor_sha256": sha(__file__), "training_audit": training, "results": results,
              "primary": {"passed": passed_primary, "comparisons": primary, "matches_controller": True},
              "checks": {"raw_option_logits_NLL": True, "atomic_unit_coverage": True, "fixed_final_checkpoints": True,
                         "strict_raw_generation": True, "source_cluster_bootstrap": True, "context_and_original_observation_provenance": True,
                         "checkpoint_file_SHA_and_live_tensor_receipts": True, "independent_tensor_deserialization": False,
                         "model_or_gpu_run": False, "Torch_imported": False},
              "limits": "Checkpoint tensors are authenticated by exact serialized-file SHA, canonical complete markers and repeated actual-evaluator tensor-digest receipts; no independent tensor deserialization or model/vision rerun. NLL is recomputed from saved raw option logits, not a reconstructed full-vocabulary logit vector. History-slot/context hashes are cross-subject matched; interval/query-mask/token hashes are independently reconstructed.",
              "privacy": "Raw QIDs, raw logits, source labels and row/source rank mapping remain private on A100. Public derivative contains ordinal cluster sufficient statistics only."}
    return report, {"schema": 1, "bootstrap": contract["bootstrap"], "datasets": derivative,
                    "raw_logits_or_ids": False, "source_labels": False}, {"PRIVATE_A100_ONLY": True, "datasets": private}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--contract", type=Path, default=Path(__file__).with_name("audit_contract.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--derivative-out", type=Path, required=True)
    parser.add_argument("--private-ranks-out", type=Path, required=True)
    args = parser.parse_args()
    os.environ.update({"CUDA_VISIBLE_DEVICES": "", "USE_HUB_KERNELS": "NO", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
    sys.dont_write_bytecode = True
    require(all(not path.exists() for path in (args.out, args.derivative_out, args.private_ranks_out)), "new_audit_outputs_required")
    started = time.monotonic()
    try:
        report, derivative, private = audit(args.root.resolve(), read(args.contract))
        write_new(args.derivative_out, derivative)
        write_new(args.private_ranks_out, private)
        report["numeric_derivative_sha256"] = sha(args.derivative_out)
        report["private_rank_mapping_sha256"] = sha(args.private_ranks_out)
    except Exception as error:
        code = str(error)
        report = {"complete": True, "passed": False, "error_type": type(error).__name__,
                  "error_code": code if re.fullmatch(r"[A-Za-z0-9_]+", code) else "private_detail_not_exported",
                  "model_or_gpu_run": False}
    report["elapsed_seconds"] = time.monotonic() - started
    write_new(args.out, report)
    print(json.dumps({"complete": True, "passed": report["passed"], "receipt_sha256": sha(args.out)}), flush=True)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
