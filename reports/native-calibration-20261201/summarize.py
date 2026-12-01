"""Final-only anonymous audit and source-cluster statistics for all8 cohorts."""

import argparse
import hashlib
import json
import math
from pathlib import Path

ARMS = ("none", "unnormalized", "conserved")
SUBJECTS = ("initial_full", *ARMS)


def require(condition, code):
    if not condition:
        raise RuntimeError(code)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def require_complete_populations(root, cfg):
    """Counts and identity only; no aggregate or per-question score reads."""
    marker = read(root / "all-eight-inference-complete.json")
    require(marker.get("complete") is True and marker.get("all_three_checkpoints_complete") is True,
            "global_eight_population_receipt_missing")
    for arm in ARMS:
        checkpoint = read(root / "train" / arm / "checkpoint-000256/complete.json")
        require(checkpoint.get("update") == 256 and checkpoint.get("files"), "a_final256_checkpoint_is_incomplete")
    for dataset, item in cfg["evaluation"]["datasets"].items():
        for subject in SUBJECTS:
            out = root / "eval" / dataset / subject
            run = read(out / "run.json")
            ids = run["ids"]
            expected = {hashlib.sha256(qid.encode()).hexdigest() + ".json" for qid in ids}
            actual = {path.name for path in (out / "questions").glob("*.json")}
            population = marker["populations"][dataset + "/" + subject]
            require(len(ids) == item["questions"] and len(set(ids)) == len(ids) and actual == expected,
                    "one_of_eight_populations_is_incomplete")
            require(population["run_sha256"] == sha(out / "run.json")
                    and population["question_count"] == population["expected_count"] == item["questions"],
                    "global_population_identity_changed")


def audit_training(root, cfg, arm, *, flow=False):
    """Engineering/parameter audit only; no QA accuracy or NLL is inspected."""
    import torch

    from trace_vl.core_vlm.data import read_split
    from trace_vl.core_vlm.train import checked_checkpoint, parameter_groups, tensor_digest

    folder = root / ("flow" if flow else "train") / arm
    target = 2 if flow else 256
    run, initial = read(folder / "run.json"), read(folder / "initialization.json")
    config = run["config"]
    required = {"native_calibration": arm, "allow_native_calibration_migration": True,
                "native_backend": "torch", "steps": 64, "mode": "grid", "pool_grid": [4, 4],
                "recent_dense_steps": 2, "native_prefix": "all", "rank": 8, "pixels": 65536,
                "timestamp_policy": "native-index-fps", "accumulation": 4, "microbatch_size": 1,
                "updates": 256, "save_every": 32, "seed": 17, "lr": 2e-5, "calibration_lr_factor": 50.}
    require(all(config.get(key) == value for key, value in required.items()) and run["world_size"] == 4,
            "training_recipe_differs_from_frozen_matched_pilot")
    require(run["manifest_sha256"] == cfg["data"]["manifest_sha256"] and sha(root / "train.jsonl") == run["manifest_sha256"],
            "training_manifest_changed")
    require(sha(root / "schedule.json") == cfg["data"]["schedule_sha256"]
            and sha(root / "train-media-index.json") == cfg["data"]["media_index_sha256"]
            and run["native_observation_binding"]["training_media_index_sha256"] == cfg["data"]["media_index_sha256"],
            "training_schedule_or_media_identity_changed")
    rows = sorted(read_split(root / "train.jsonl", "train"), key=lambda row: row["id"])
    require([row["id"] for row in rows] == run["ids"] and len(rows) == 4096, "training_question_population_changed")
    require(run["initial_checkpoint"]["run"] == cfg["common_initialization"]["receipt"]["run"]
            and run["initial_checkpoint"]["update"] == 256
            and run["initial_checkpoint"]["adapter_sha256"] == cfg["common_initialization"]["receipt"]["adapter_sha256"],
            "training_parent_is_not_common_F256")
    parent_sha = cfg["common_initialization"]["receipt"]["adapter_sha256"]
    proof = initial["calibration_initialization"]
    require(initial["lora_sha256"] == parent_sha and proof.get("parent_lora_exact") is True
            and proof.get("parent_lora_sha256") == proof.get("loaded_lora_sha256") == parent_sha
            and proof.get("calibration_zero") is True and proof.get("fresh_optimizer") is True,
            "initialization_is_not_exact_common_LoRA_and_fresh_zero_calibration")
    require(run["model_backend"]["policy"] == "hf-torch-reference-v1"
            and run["model_backend"]["before_backbone"] is True
            and not any(item["optimized_vendor"] for item in run["model_backend"]["providers"].values()),
            "backend_policy_is_not_four_HF_Torch_references")
    package = root / "source/src/trace_vl/core_vlm"
    require(all(sha(package / name) == fingerprint for name, fingerprint in run["code"].items()), "executed_training_source_changed")
    checkpoint = folder / f"checkpoint-{target:06d}"
    receipt = checked_checkpoint(checkpoint, run["id"])
    require(receipt["update"] == target, "wrong_fixed_checkpoint")
    state = torch.load(checkpoint / "training.pt", map_location="cpu", weights_only=True)
    parameters = state["parameters"]
    groups = parameter_groups(parameters)
    require(not groups["temporal"] and groups["lora"], "undeclared_trainable_module_or_missing_LoRA")
    expected_calibration = 0 if arm == "none" else 65792
    require(sum(value.numel() for value in groups["calibration"].values()) == expected_calibration,
            "calibration_parameter_budget_changed")
    expected_names = {f"calibrators.{index}.{name}" for index in (15, 27) for name in ("weight", "bias")}
    require(set(groups["calibration"]) == (set() if arm == "none" else expected_names), "calibration_parameter_names_changed")
    require(all(value.dtype == torch.float32 and bool(torch.isfinite(value).all()) for value in parameters.values()),
            "nonfinite_or_wrong_precision_trainable_parameters")
    require(set(parameters) == set(groups["lora"]) | set(groups["calibration"]), "unknown_parameter_prefix")
    for name, values in groups.items():
        marker = receipt["parameter_groups"][name]
        require(marker["sha256"] == tensor_digest(values)
                and marker["parameters"] == sum(value.numel() for value in values.values()), "checkpoint_group_binding_changed")
    require(tensor_digest(groups["lora"]) != parent_sha, "LoRA_never_changed")
    if arm != "none":
        require(any(bool(value.any()) for value in groups["calibration"].values()), "calibration_never_changed")
    optimizer = state["optimizer"]
    require(len(optimizer["param_groups"]) == (1 if arm == "none" else 2), "optimizer_group_count_changed")
    require(len(optimizer["state"]) == len(parameters)
            and all(float(value["step"]) == target for value in optimizer["state"].values()),
            "optimizer_step_counts_do_not_show_fresh_pilot")
    metrics = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines() if line.strip()]
    schedule = read(root / "schedule.json")
    require(len(metrics) == target and state["metrics"] == metrics, "checkpoint_metrics_or_resume_suffix_changed")
    positive_calibration = set()
    for index, metric in enumerate(metrics):
        expected_lr = 2e-5 * (.1 + .9 * .5 * (1 + math.cos(math.pi * index / 255)))
        require(metric["update"] == index + 1 and metric["question_ids_by_rank"] == schedule[index]
                and metric["effective_batch_size"] == 16 and metric["microbatch_size"] == 1,
                "training_QA_order_or_counts_changed")
        require(math.isclose(metric["lr"], expected_lr, rel_tol=1e-10, abs_tol=1e-14)
                and math.isclose(metric["calibration_learning_rate"], 0. if arm == "none" else expected_lr * 50,
                                 rel_tol=1e-10, abs_tol=1e-14), "matched_learning_rate_schedule_changed")
        for key in ("lora_gradient_norm_after_clip", "lora_parameter_update_l2", "calibration_gradient_norm_after_clip", "calibration_parameter_update_l2"):
            require(math.isfinite(metric[key]) and metric[key] >= 0, "nonfinite_gradient_or_parameter_movement")
        inner = metric["calibration_inner_gradient_norms_after_clip"]
        require(set(inner) == set(groups["calibration"]) and all(math.isfinite(value) and value >= 0 for value in inner.values()),
                "missing_or_nonfinite_calibration_gradient_tensor")
        positive_calibration.update(name for name, value in inner.items() if value > 0)
    require(any(metric["lora_gradient_norm_after_clip"] > 0 and metric["lora_parameter_update_l2"] > 0 for metric in metrics),
            "LoRA_has_no_real_QA_update")
    if arm != "none":
        require(positive_calibration == expected_names
                and any(metric["calibration_parameter_update_l2"] > 0 for metric in metrics), "calibration_mechanism_has_no_real_QA_update")
    parity = []
    for rank in range(4):
        item = read(folder / f"native-parity-rank{rank}.json")
        require(item.get("passed") is True, "one_rank_native_parity_missing")
        if arm != "none":
            require(item.get("raw_greedy_equal") is True and item.get("prefix_exact") is True
                    and item.get("teacher_forced_max_all_vocab_logit_gap") == 0.
                    and item.get("cached_max_all_vocab_logit_gap") == 0., "zero_init_calibration_parity_not_exact")
        parity.append(sha(folder / f"native-parity-rank{rank}.json"))
    return {"passed": True, "run": run["id"], "updates": target, "qa_presentations": target * 16,
            "initial_lora_sha256": parent_sha, "final_lora_sha256": tensor_digest(groups["lora"]),
            "initial_parameter_groups": initial["parameter_groups"],
            "added_parameters": expected_calibration, "fresh_optimizer_steps": target,
            "parameter_groups": receipt["parameter_groups"], "checkpoint": receipt,
            "metrics_sha256": sha(folder / "metrics.jsonl"), "native_parity_sha256": parity,
            "model_backend": run["model_backend"], "observation_binding": run["native_observation_binding"],
            "source_code": run["code"], "model_sha256": hashlib.sha256(canonical(run["model"]).encode()).hexdigest(),
            "sum_update_wall_seconds": sum(item["seconds_per_update"] for item in metrics),
            "peak_allocated_gib": max(item["peak_allocated_gib_max"] for item in metrics)}


def paired_metric(rows, left, right, metric, *, scale=1., samples=4000, seed=23):
    """Question-weighted left-minus-right, resampling source_group/video clusters."""
    import numpy as np

    grouped = {}
    for row in rows:
        key = row.get("source_group", row["video"])
        value = float(left[row["id"]][metric]) - float(right[row["id"]][metric])
        require(math.isfinite(value), "nonfinite_pair_difference")
        group = grouped.setdefault(key, [0., 0])
        group[0] += value
        group[1] += 1
    require(bool(grouped), "empty_paired_population")
    values = np.array([grouped[key] for key in sorted(grouped)], dtype=np.float64)
    interval = None
    if len(values) > 1:
        rng = np.random.default_rng(seed)
        draws = values[rng.integers(len(values), size=(samples, len(values)))].sum(axis=1)
        interval = np.quantile(scale * draws[:, 0] / draws[:, 1], [.025, .975]).tolist()
    return {"n": len(rows), "source_clusters": len(values), "delta_left_minus_right": float(scale * values[:, 0].sum() / values[:, 1].sum()),
            "ci95": interval, "bootstrap_samples": samples, "seed": seed,
            "unit": "source_group else video; question-weighted; clusters sorted before draws"}


def primary_decision(comparisons):
    keys = ("conserved_minus_none", "conserved_minus_unnormalized")
    passed = all(comparisons[key]["ci95"] is not None and comparisons[key]["ci95"][1] < 0 for key in keys)
    return {"passed": passed, "metric": "option-normalized gold NLL; negative conserved-minus-control is better",
            "criterion": "both paired95%CI upper bounds below0", "comparisons": comparisons,
            "scope": "Exploratory reused-development progression criterion, not a confirmatory paper claim"}


def summarize(root):
    from trace_vl.core_vlm.control import select_records
    from trace_vl.core_vlm.data import read_split
    from trace_vl.core_vlm.native_calibration_evaluate import validate_prediction
    from trace_vl.core_vlm.t2_evaluate import summarize as cohort_summary

    cfg = read(root / "protocol.json")
    require(cfg["analysis"]["bootstrap_samples"] == 4000 and cfg["analysis"]["bootstrap_seed"] == 23,
            "frozen_bootstrap_policy_changed")
    require_complete_populations(root, cfg)
    audits = {arm: audit_training(root, cfg, arm) for arm in ARMS}
    for key in ("initial_lora_sha256", "model_backend", "observation_binding", "source_code", "model_sha256"):
        require(len({canonical(item[key]) for item in audits.values()}) == 1, "matched_training_identity_changed")
    require(audits["unnormalized"]["parameter_groups"]["calibration"]["parameters"]
            == audits["conserved"]["parameter_groups"]["calibration"]["parameters"] == 65792,
            "same_parameter_control_not_matched")
    require(audits["unnormalized"]["initial_parameter_groups"]["calibration"]
            == audits["conserved"]["initial_parameter_groups"]["calibration"],
            "bias_controls_did_not_start_from_identical_zero_tensors")
    results, evidence = {}, {}
    primary = None
    for dataset, item in cfg["evaluation"]["datasets"].items():
        require(sha(item["manifest"]) == item["sha256"], "development_manifest_changed")
        rows = select_records(read_split(Path(item["manifest"]), "val"), 0)
        reports, predictions, identities, metrics = {}, {}, {}, {}
        for subject in SUBJECTS:
            out = root / "eval" / dataset / subject
            identities[subject] = read(out / "run.json")
            reports[subject] = read(out / "report.json")
            require(reports[subject].get("completed") is True and reports[subject]["n"] == item["questions"], "one_of_eight_reports_incomplete")
            raw = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines() if line.strip()]
            predictions[subject] = {entry["id"]: entry for entry in raw}
            expected = cohort_summary(rows, raw, identities[subject]["id"])
            require(all(reports[subject][key] == value for key, value in expected.items()), "saved_report_does_not_reproduce")
            # Export only the aggregate schema. The saved cohort report may
            # include a frozen cache-producer identity containing private maps.
            reports[subject] = expected
        baseline_observations = {row["id"]: {"observation": predictions["initial_full"][row["id"]]["observation"]} for row in rows}
        for subject in SUBJECTS:
            metrics[subject] = {row["id"]: validate_prediction(row, predictions[subject][row["id"]], identities[subject], baseline_observations) for row in rows}
        for row in rows:
            units = [predictions[subject][row["id"]] for subject in SUBJECTS]
            require(len({canonical(unit["observation"]) for unit in units}) == 1, "cross_arm_observation_changed")
            require(len({canonical(unit["architecture"]["calibration_context"]) for unit in units}) == 1,
                    "cross_arm_question_or_history_context_changed")
        require(len({canonical(identities[subject]["runtime_backend"]) for subject in SUBJECTS}) == 1,
                "cross_arm_evaluation_backend_changed")
        pairs = {}
        for left, right in (("conserved", "none"), ("conserved", "unnormalized"),
                            ("none", "initial_full"), ("unnormalized", "initial_full"), ("conserved", "initial_full")):
            pairs[left + "_minus_" + right] = {
                "nll": paired_metric(rows, metrics[left], metrics[right], "gold_option_nll"),
                "strict_accuracy_pp": paired_metric(rows, metrics[left], metrics[right], "strict_correct", scale=100.),
                "option_accuracy_pp": paired_metric(rows, metrics[left], metrics[right], "choice_correct", scale=100.),
            }
        if dataset == "nextqa":
            primary = primary_decision({key: pairs[key]["nll"] for key in ("conserved_minus_none", "conserved_minus_unnormalized")})
        retention = {subject: {category: {metric: reports[subject]["ovo_available_category_macros"][category][metric]
                                - reports["initial_full"]["ovo_available_category_macros"][category][metric]
                                for metric in ("strict_accuracy", "option_accuracy", "gold_option_nll")}
                              for category in reports[subject].get("ovo_available_category_macros", {})}
                     for subject in ARMS}
        results[dataset] = {"scores": reports, "paired_source_cluster": pairs,
                            "retention_available_task_macros_minus_initial_full": retention,
                            "retention_scope": "Co-report only; no predeclared noninferiority margin or automatic perception claim"}
        evidence[dataset] = {subject: {"run_sha256": sha(root / "eval" / dataset / subject / "run.json"),
                                      "report_sha256": sha(root / "eval" / dataset / subject / "report.json"),
                                      "predictions_sha256": sha(root / "eval" / dataset / subject / "predictions.jsonl"),
                                      "feature_cache_producer_sha256": hashlib.sha256(canonical(identities[subject]["feature_cache_producer"]).encode()).hexdigest(),
                                      "questions": item["questions"]} for subject in SUBJECTS}
    require(primary is not None, "primary_dataset_missing")
    return {"complete": True, "protocol": cfg["protocol"], "protocol_sha256": sha(root / "protocol.json"),
            "summarizer_sha256": sha(__file__), "training_audit": audits, "prediction_evidence": evidence,
            "primary": primary, "results": results,
            "scope": "Three matched models from common F256 on the same balanced4096 curriculum; architecture comparisons are conserved vs continuedF AND same-parameter bias. Initial_full deltas combine continuation/curriculum and are not architecture gains. Reused1744/674 development; no official or continuous-memory claim.",
            "bootstrap": cfg["analysis"], "auto_scale_or_backend_adoption": False}


def markdown(report):
    lines = ["# Native calibration matched pilot", "", report["scope"], "", "All three final256 checkpoints and all eight complete development cohorts were audited.", "",
             "| Dataset | Subject | Strict % | Choice % | Format % | Option NLL |", "|---|---|---:|---:|---:|---:|"]
    for dataset, result in report["results"].items():
        for subject in SUBJECTS:
            item = result["scores"][subject]
            lines.append(f"| {dataset} | {subject} | {100*item['strict_accuracy']:.2f} | {100*item['option_accuracy']:.2f} | {100*item['format_valid_fraction']:.2f} | {item['gold_option_nll']:.6f} |")
    lines += ["", "Primary: " + ("passed" if report["primary"]["passed"] else "not passed") + " the frozen joint NLL progression criterion.", ""]
    for name, item in report["primary"]["comparisons"].items():
        lines.append(f"- {name}: NLL delta {item['delta_left_minus_right']:+.6f}; source-cluster95%CI {item['ci95']}.")
    lines += ["", "OVO available BT/RT task macros and retention versus initial_full are co-reported in final_report.json. No retention noninferiority margin was specified. No scale-up or backend adoption occurs automatically."]
    return "\n".join(lines) + "\n"


def main():
    import os
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(root / "source/src"))
    report = summarize(root)
    for name, value in (("final_report.json", json.dumps(report, indent=2, allow_nan=False) + "\n"),
                        ("final_results.md", markdown(report))):
        temporary = root / (name + ".partial")
        temporary.write_text(value)
        temporary.replace(root / name)
    print(json.dumps({"complete": True, "training_arms": 3, "evaluation_cohorts": 8,
                      "primary_passed": report["primary"]["passed"], "final_report_sha256": sha(root / "final_report.json")}), flush=True)


if __name__ == "__main__":
    main()
