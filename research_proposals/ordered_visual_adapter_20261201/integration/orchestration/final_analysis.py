"""CPU-only, complete-six-population paired analysis; anonymous output only."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics

RELEASE = "c2559e24575e1d622b9927a4e026388da72442e9be4d45c1575ac5b747ca1669"
ARMS = ("F", "T", "S")
REALTIME = ("OCR", "ACR", "ATR", "STU", "FPD", "OJR")


def require(value, code):
    if not value:
        raise ValueError(code)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def complete_gate(root, protocol):
    """Read identity/coverage only before ANY report or prediction content."""
    require(protocol["source_release"] == RELEASE, "frozen_release_required")
    spec = protocol["analysis"]["paired_source_cluster_bootstrap"]
    require(spec == {"draws": 4000, "seed": 23, "question_weighted": True, "confidence": .95},
            "frozen_bootstrap_required")
    populations, schedule, receipts, training_ids, pinned_release = {}, None, {}, {}, None
    for arm in ARMS:
        training = read(root / "train" / arm / "run.json")
        checkpoint = root / "train" / arm / "checkpoint-000256"
        receipt = read(checkpoint / "complete.json")
        release = training.get("ordered_release", {})
        require(release.get("id") == digest({k: v for k, v in release.items() if k != "id"}) == RELEASE
                and (pinned_release is None or release == pinned_release), "pinned_release_payload_differs")
        pinned_release = release
        require(training.get("id") == digest({k: v for k, v in training.items() if k != "id"})
                and training.get("ordered_release", {}).get("id") == RELEASE
                and training.get("world_size") == 4 and training["config"].get("ordered_arm") == arm
                and training["config"].get("updates") == 256 and receipt.get("update") == 256
                and receipt.get("run") == training["id"], "three_final_matched_models_required")
        require(training.get("manifest_sha256") == protocol["data"]["manifest_sha256"]
                and all(training["config"].get(key) == value for key, value in {
                    "seed": 17, "accumulation": 4, "microbatch_size": 1, "lr": 2e-5,
                    "ordered_adapter_lr_factor": 50.}.items())
                and all(training.get("initial_checkpoint", {}).get(key) == value
                        for key, value in protocol["common_parent"].items()), "matched_training_contract_differs")
        require({"training.pt", "adapter/adapter_config.json", "adapter/adapter_model.safetensors"}
                <= set(receipt.get("files", {})), "complete_checkpoint_files_required")
        receipts[arm], training_ids[arm] = receipt, training["id"]
        current = training.get("ordered_schedule_sha256")
        require(current and (schedule is None or schedule == current), "same_frozen_schedule_required")
        schedule = current
        for name, expected in receipt["files"].items():
            relative = Path(name)
            require(not relative.is_absolute() and ".." not in relative.parts
                    and sha(checkpoint / relative) == expected, "checkpoint_file_identity_differs")
    for dataset, item in protocol["evaluation"]["datasets"].items():
        shared = None
        for arm in ARMS:
            folder = root / "eval" / dataset / arm
            run = read(folder / "run.json")
            ids = run.get("ids", [])
            require(run.get("id") == digest({k: v for k, v in run.items() if k != "id"})
                    and run.get("protocol") == "ordered-visual-capped-development-eval-v1"
                    and run.get("release") == pinned_release
                    and run.get("checkpoint") == receipts[arm] and run.get("training_run") == training_ids[arm]
                    and run.get("config", {}).get("ordered_arm") == arm
                    and len(ids) == len(set(ids)) == item["questions"]
                    and run.get("manifest_sha256") == item["sha256"], "complete_evaluation_identity_differs")
            expected = {hashlib.sha256(key.encode()).hexdigest() + ".json" for key in ids}
            require({path.name for path in (folder / "questions").glob("*.json")} == expected
                    and (folder / "report.json").is_file() and (folder / "predictions.jsonl").is_file(),
                    "all_six_complete_populations_required_before_quality")
            current = [ids, run.get("videos"), run.get("feature_cache_producer"), run.get("model"), run.get("backend")]
            require(shared is None or current == shared, "matched_observations_cache_backend_required")
            shared = current
            populations[dataset, arm] = (folder, run)
    require(len(populations) == 6 and set(protocol["evaluation"]["datasets"]) == {"nextqa", "ovo"},
            "exactly_six_populations_required")
    # The six existence+identity+coverage gates above all pass before reports
    # are opened. Every report must independently attest full completion.
    for (dataset, arm), (folder, run) in populations.items():
        report = read(folder / "report.json")
        require(report.get("completed") is True and report.get("run") == run["id"]
                and report.get("ordered_arm") == arm
                and report.get("n") == protocol["evaluation"]["datasets"][dataset]["questions"],
                "all_six_complete_reports_required_before_predictions")
    return populations


def metrics(row, prediction, run_id):
    require(prediction.get("run") == run_id and prediction.get("id") == row["id"]
            and prediction.get("video") == row["video"] and prediction.get("task") == row.get("task"),
            "prediction_row_identity_differs")
    values = prediction.get("option_logits")
    gold = row.get("answer")
    require(isinstance(values, list) and len(values) == len(row["options"])
            and type(gold) is int and 0 <= gold < len(values)
            and all(type(value) in (int, float) and math.isfinite(value) for value in values),
            "finite_complete_option_logits_required")
    maximum = max(values)
    nll = math.log(math.fsum(math.exp(value - maximum) for value in values)) + maximum - values[gold]
    response = prediction.get("answer")
    require(isinstance(response, str), "raw_answer_required")
    match = re.fullmatch(r"\s*([A-Z])[.)]?\s*", response)
    choice = ord(match[1]) - ord("A") if match else None
    correct = choice == gold and choice is not None and 0 <= choice < len(values)
    require(prediction.get("metric") == "strict_mc_accuracy" and prediction.get("correct") is correct
            and prediction.get("choice") == max(range(len(values)), key=values.__getitem__)
            and math.isclose(prediction.get("gold_option_nll", float("nan")), nll, rel_tol=1e-6, abs_tol=1e-6),
            "saved_metrics_do_not_reproduce")
    cluster = row.get("source_group") or row["video"]
    require((prediction.get("source_group") or prediction["video"]) == cluster, "source_cluster_differs")
    return {"cluster": cluster, "task": row.get("task"), "nll": nll, "accuracy": int(correct)}


def percentile(values, probability):
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def paired(left, right, *, macro_tasks=None, draws=4000, seed=23):
    require(len(left) == len(right) and left, "nonempty_paired_population_required")
    groups = defaultdict(list)
    for first, second in zip(left, right, strict=True):
        require(first["cluster"] == second["cluster"] and first["task"] == second["task"],
                "paired_source_or_task_differs")
        groups[first["cluster"]].append({"task": first["task"], "nll": first["nll"] - second["nll"],
                                         "accuracy": first["accuracy"] - second["accuracy"]})
    tasks = sorted(set(macro_tasks or []))
    if macro_tasks is not None and not tasks:
        return {"established": False, "reason": "no_RT_task_coverage", "tasks": []}
    def aggregate(selected, key):
        if macro_tasks is None:
            return statistics.mean(item[key] for item in selected)
        task_values = {task: [item[key] for item in selected if item["task"] == task] for task in tasks}
        if any(not items for items in task_values.values()):
            return None
        return statistics.mean(statistics.mean(items) for items in task_values.values())
    keys = sorted(groups)
    all_items = [item for key in keys for item in groups[key]]
    observed = {key: aggregate(all_items, key) for key in ("nll", "accuracy")}
    rng, samples = random.Random(seed), {"nll": [], "accuracy": []}
    for _ in range(draws):
        sample = [item for _index in keys for item in groups[keys[rng.randrange(len(keys))]]]
        for key in samples:
            value = aggregate(sample, key)
            if value is None:
                return {"established": False, "reason": "RT_task_absent_in_cluster_resample", "tasks": tasks}
            samples[key].append(value)
    return {"established": True, "questions": len(left), "source_clusters": len(keys), "tasks": tasks,
            "bootstrap_draws": draws, "seed": seed, "question_weighted_within_task": True,
            **{key: {"delta_T_minus_control": observed[key] * (100 if key == "accuracy" else 1),
                     "ci95": [percentile(samples[key], p) * (100 if key == "accuracy" else 1) for p in (.025, .975)]}
               for key in samples}}


def decide(next_comparisons, rt_comparisons):
    nll = all(item["established"] and item["nll"]["ci95"][1] < 0 for item in next_comparisons.values())
    practical = next_comparisons["T_minus_F"]["accuracy"]["delta_T_minus_control"] >= 1.
    retention = all(item["established"] and item["accuracy"]["ci95"][0] > -1 for item in rt_comparisons.values())
    return {"NLL_gate_passed": nll, "practical_T_minus_F_1pp_passed": practical,
            "RT_guardrail_established_and_passed": retention,
            "development_progression": "continue_to_review" if nll and practical and retention else "hold_no_scale_up",
            "automatic_scale_up": False, "method_benefit_or_novelty_established": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("protocol.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not args.out.exists(), "CPU_only_new_output_required")
    protocol = read(args.protocol)
    populations = complete_gate(args.root, protocol)
    all_metrics, artifact_hashes = {}, {}
    for dataset, item in protocol["evaluation"]["datasets"].items():
        require(sha(item["manifest"]) == item["sha256"], "pinned_evaluation_manifest_differs")
        rows = []
        for line in Path(item["manifest"]).read_text().splitlines():
            row = json.loads(line)
            if row.get("split") == "val":
                row["video"] = str((Path(item["manifest"]).parent / row["video"]).resolve())
                rows.append(row)
        by_id = {row["id"]: row for row in rows}
        require(len(rows) == len(by_id) == item["questions"], "manifest_complete_coverage_differs")
        for arm in ARMS:
            folder, run = populations[dataset, arm]
            require(set(run["ids"]) == set(by_id), "run_manifest_ID_coverage_differs")
            predictions = [json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines()]
            found = {item["id"]: item for item in predictions}
            require(len(predictions) == len(found) == len(by_id) and set(found) == set(by_id),
                    "prediction_complete_coverage_differs")
            all_metrics[dataset, arm] = [metrics(by_id[key], found[key], run["id"]) for key in run["ids"]]
            artifact_hashes[dataset + "/" + arm] = {name: sha(folder / name)
                for name in ("run.json", "report.json", "predictions.jsonl")}
    comparisons = {name: paired(all_metrics["nextqa", "T"], all_metrics["nextqa", arm])
                   for arm, name in (("F", "T_minus_F"), ("S", "T_minus_S"))}
    tasks = sorted({item["task"] for item in all_metrics["ovo", "T"] if item["task"] in REALTIME})
    retention = {name: paired(all_metrics["ovo", "T"], all_metrics["ovo", arm], macro_tasks=tasks)
                 for arm, name in (("F", "T_minus_F"), ("S", "T_minus_S"))}
    arm_summary = {dataset: {arm: {"questions": len(all_metrics[dataset, arm]),
                        "strict_accuracy_percent": 100 * statistics.mean(item["accuracy"] for item in all_metrics[dataset, arm]),
                        "option_normalized_gold_NLL": statistics.mean(item["nll"] for item in all_metrics[dataset, arm])}
                    for arm in ARMS} for dataset in ("nextqa", "ovo")}
    result = {"complete": True, "anonymous": True, "release_id": RELEASE, "script_sha256": sha(__file__),
              "protocol_sha256": sha(args.protocol), "all_six_complete_before_quality": True,
              "private_artifact_hashes": artifact_hashes, "per_arm": arm_summary, "NExT_paired": comparisons,
              "OVO_available_RT_task_macro_paired": retention, "RT_tasks_present": tasks,
              "RT_tasks_absent": sorted(set(REALTIME) - set(tasks)), **decide(comparisons, retention),
              "scope": "Reused NExT1744/OVO674 development; not official scores; one paired training seed",
              "official_primary_metric_frozen": False, "source_ids_raw_QA_or_predictions_exported": False}
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
