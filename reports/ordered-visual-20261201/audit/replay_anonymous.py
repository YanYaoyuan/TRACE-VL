"""Reproduce ordered-pilot metrics and paired CIs from anonymous cluster sums.

Pure stdlib numeric analysis, independent of project and frozen analysis code.
The sums cannot independently prove correct model execution or provenance.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

ARMS = ("F", "T", "S")
RT = ("OCR", "ACR", "ATR", "STU", "FPD", "OJR")


def need(condition, code):
    if not condition:
        raise ValueError(code)


def quantile(values, p):
    values = sorted(values)
    position = p * (len(values) - 1)
    index = int(position)
    fraction = position - index
    return values[index] if fraction == 0 else values[index] * (1 - fraction) + values[index + 1] * fraction


def aggregate(groups, weights, control, tasks):
    totals = {}
    for index, multiplicity in weights.items():
        for cell in groups[index]["tasks"]:
            task = cell["task"] if tasks is not None else "all"
            if tasks is not None and task not in tasks:
                continue
            item = totals.setdefault(task, {"n": 0, "nll": [], "accuracy": []})
            item["n"] += cell["n"] * multiplicity
            item["nll"].append((cell["arms"]["T"]["nll_sum"] - cell["arms"][control]["nll_sum"]) * multiplicity)
            item["accuracy"].append((cell["arms"]["T"]["correct_sum"] - cell["arms"][control]["correct_sum"]) * multiplicity)
    if tasks is not None and set(totals) != set(tasks):
        return None
    return {key: math.fsum(math.fsum(item[key]) / item["n"] for item in totals.values()) / len(totals)
            for key in ("nll", "accuracy")}


def paired(data, control, tasks):
    groups = data["groups"]
    if tasks is not None and not tasks:
        return {"established": False, "reason": "no_RT_task_coverage", "tasks": []}
    count = len(groups)
    observed = aggregate(groups, dict.fromkeys(range(count), 1), control, tasks)
    samples, generator = {"nll": [], "accuracy": []}, random.Random(23)
    for _ in range(4000):
        weights = Counter(generator.randrange(count) for _ in range(count))
        value = aggregate(groups, weights, control, tasks)
        if value is None:
            return {"established": False, "reason": "RT_task_absent_in_cluster_resample", "tasks": tasks}
        for key in samples:
            samples[key].append(value[key])
    return {"established": True, "questions": data["questions"], "source_clusters": count,
            "tasks": tasks or [], "bootstrap_draws": 4000, "seed": 23,
            "question_weighted_within_task": True, **{
                key: {"delta_T_minus_control": observed[key] * (100 if key == "accuracy" else 1),
                      "ci95": [quantile(samples[key], p) * (100 if key == "accuracy" else 1)
                               for p in (.025, .975)]} for key in samples}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statistics", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data, report = (json.loads(path.read_bytes()) for path in (args.statistics, args.report))
    need(not args.out.exists(), "fresh_output_required")
    need(data.get("passed") is True and data.get("anonymous") is True
         and data.get("final_report_sha256") == hashlib.sha256(args.report.read_bytes()).hexdigest()
         and data.get("private_artifact_hashes") == report.get("private_artifact_hashes"), "export_report_binding_differs")
    datasets = data["datasets"]
    summaries = {}
    for name, dataset in datasets.items():
        groups = dataset["groups"]
        need([group["index"] for group in groups] == list(range(dataset["source_clusters"])), "cluster_order_differs")
        need(sum(cell["n"] for group in groups for cell in group["tasks"]) == dataset["questions"], "count_differs")
        summaries[name] = {arm: {"questions": dataset["questions"],
            "strict_accuracy_percent": 100 * sum(cell["arms"][arm]["correct_sum"] for group in groups
                                                for cell in group["tasks"]) / dataset["questions"],
            "option_normalized_gold_NLL": math.fsum(cell["arms"][arm]["nll_sum"] for group in groups
                                                   for cell in group["tasks"]) / dataset["questions"]} for arm in ARMS}
    tasks = sorted({cell["task"] for group in datasets["ovo"]["groups"] for cell in group["tasks"] if cell["task"] in RT})
    next_pairs = {"T_minus_" + arm: paired(datasets["nextqa"], arm, None) for arm in ("F", "S")}
    rt_pairs = {"T_minus_" + arm: paired(datasets["ovo"], arm, tasks) for arm in ("F", "S")}
    nll = all(value["established"] and value["nll"]["ci95"][1] < 0 for value in next_pairs.values())
    practical = next_pairs["T_minus_F"]["accuracy"]["delta_T_minus_control"] >= 1
    retention = all(value["established"] and value["accuracy"]["ci95"][0] > -1 for value in rt_pairs.values())
    recomputed = {"per_arm": summaries, "NExT_paired": next_pairs,
        "OVO_available_RT_task_macro_paired": rt_pairs, "RT_tasks_present": tasks,
        "RT_tasks_absent": sorted(set(RT) - set(tasks)), "NLL_gate_passed": nll,
        "practical_T_minus_F_1pp_passed": practical, "RT_guardrail_established_and_passed": retention,
        "development_progression": "continue_to_review" if nll and practical and retention else "hold_no_scale_up",
        "automatic_scale_up": False, "method_benefit_or_novelty_established": False}
    errors = []
    def compare(actual, expected):
        if isinstance(actual, dict):
            need(set(actual) <= set(expected), "missing_report_fields")
            for key in actual:
                compare(actual[key], expected[key])
        elif isinstance(actual, list):
            need(len(actual) == len(expected), "list_length_differs")
            for left, right in zip(actual, expected, strict=True):
                compare(left, right)
        elif type(actual) in (int, float) and type(expected) in (int, float):
            errors.append(abs(actual - expected))
            need(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10), "numeric_replay_differs")
        else:
            need(actual == expected, "categorical_replay_differs")
    compare(recomputed, report)
    result = {"complete": True, "passed": True, "independent_numeric_replay": True,
        "statistics_sha256": hashlib.sha256(args.statistics.read_bytes()).hexdigest(),
        "report_sha256": hashlib.sha256(args.report.read_bytes()).hexdigest(),
        "replay_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "absolute_tolerance": 1e-10, "relative_tolerance": 1e-10, "max_absolute_difference": max(errors),
        "numeric_values_compared": len(errors), "recomputed": recomputed,
        "scope": "Anonymous sufficient-statistic replay; raw-inference validation belongs to A100 auditor"}
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: result[key] for key in ("complete", "passed", "numeric_values_compared", "max_absolute_difference")}))


if __name__ == "__main__":
    main()
