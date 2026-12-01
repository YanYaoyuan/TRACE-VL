"""Independent CPU verification of a complete T2 gzip JSON evidence bundle.

Only stdlib and NumPy are used. No project scorer, summarizer, model, or remote
resource is imported. Report FP64 values use absolute tolerance1e-9; saved
per-question FP32 NLL uses the existing relative/absolute1e-6 tolerance.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np


ARMS = ("pair", "unary", "marginal")
ALIASES = {"pair": "P", "unary": "S", "marginal": "U"}
DRAWS, SEED = 4000, 23
REPORT_TOL, RAW_NLL_TOL = 1e-9, 1e-6
COHORTS = {"nextqa": 1744, "ovo": 674}


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Comparisons:
    def __init__(self):
        self.numeric = self.counts = self.booleans = self.raw_nll = self.failures = 0
        self.maximum = {"absolute_error": 0., "path": None}
        self.raw_maximum = {"absolute_error": 0., "path": None}
        self.examples = []

    def error(self, path, expected, actual, message):
        self.failures += 1
        if len(self.examples) < 30:
            self.examples.append({"path": path, "expected": repr(expected),
                                  "actual": repr(actual), "message": message})

    def number(self, path, expected, actual, *, raw=False):
        if raw:
            self.raw_nll += 1
        else:
            self.numeric += 1
        tolerance = RAW_NLL_TOL if raw else REPORT_TOL
        if type(actual) not in (int, float) or not math.isfinite(actual):
            self.error(path, expected, actual, "finite numeric value required")
            return
        error = abs(float(actual) - float(expected))
        maximum = self.raw_maximum if raw else self.maximum
        if error > maximum["absolute_error"]:
            maximum.update(absolute_error=error, path=path)
        valid = (math.isclose(float(actual), float(expected), rel_tol=tolerance, abs_tol=tolerance)
                 if raw else error <= tolerance)
        if not valid:
            rule = "relative/absolute" if raw else "absolute"
            self.error(path, expected, actual, f"{rule} error exceeds {tolerance}")

    def count(self, path, expected, actual):
        self.counts += 1
        if type(actual) is not int or actual != expected:
            self.error(path, expected, actual, "exact integer count required")

    def boolean(self, path, expected, actual):
        self.booleans += 1
        if type(actual) is not bool or actual is not expected:
            self.error(path, expected, actual, "exact boolean required")

    def output(self):
        return {"report_numeric_comparisons": self.numeric, "exact_count_comparisons": self.counts,
                "exact_boolean_comparisons": self.booleans, "raw_fp32_nll_comparisons": self.raw_nll,
                "report_absolute_tolerance": REPORT_TOL, "raw_fp32_nll_absolute_tolerance": RAW_NLL_TOL,
                "raw_fp32_nll_relative_tolerance": RAW_NLL_TOL,
                "maximum_report_numeric_error": self.maximum,
                "maximum_raw_fp32_nll_error": self.raw_maximum,
                "failure_count": self.failures, "failure_examples": self.examples}


def arm_value(mapping, arm):
    key = arm if arm in mapping else ALIASES[arm]
    require(key in mapping, f"missing arm {arm}")
    return mapping[key]


def score_rows(rows, dataset, checks):
    require(len(rows) == COHORTS[dataset], f"incomplete raw cohort: {dataset}")
    require(len({row["id"] for row in rows}) == len(rows), f"duplicate raw IDs: {dataset}")
    metrics = {arm: {} for arm in ARMS}
    for row in rows:
        require(isinstance(row["id"], str) and isinstance(row["source_group"], str)
                and isinstance(row["task"], str), "raw ID/source/task labels must be strings")
        n, gold = row["option_count"], row["gold"]
        require(type(n) is int and 2 <= n <= 26 and type(gold) is int and 0 <= gold < n,
                f"invalid raw options/gold: {row['id']}")
        observation_hashes = set()
        for arm in ARMS:
            item = arm_value(row["arms"], arm)
            require(isinstance(item["answer"], str), "raw answer must be text")
            values = item["option_logits"]
            require(isinstance(values, list) and len(values) == n
                    and all(type(x) in (int, float) and math.isfinite(x) for x in values),
                    f"invalid raw option logits: {row['id']}/{arm}")
            # Independent strict raw-letter parser, including the valid-option
            # range check; no extraction of a letter from explanatory prose.
            match = re.fullmatch(r"\s*([A-Z])[.)]?\s*", item["answer"])
            parsed = ord(match[1]) - ord("A") if match else None
            valid = parsed is not None and 0 <= parsed < n
            choice = max(range(n), key=lambda i: values[i])
            maximum = max(values)
            nll = maximum + math.log(math.fsum(math.exp(x - maximum) for x in values)) - values[gold]
            path = f"raw_evidence.{dataset}.{row['id']}.{arm}"
            checks.count(path + ".choice", choice, item["choice"])
            checks.number(path + ".gold_option_nll", nll, item["gold_option_nll"], raw=True)
            observation = item["observation_sha256"]
            require(isinstance(observation, str) and re.fullmatch(r"[0-9a-f]{64}", observation) is not None,
                    "invalid exported observation hash")
            observation_hashes.add(observation)
            metrics[arm][row["id"]] = {"strict": int(valid and parsed == gold), "choice": int(choice == gold),
                                       "format": int(valid), "nll": nll}
        require(len(observation_hashes) == 1, f"exported observations differ between arms: {row['id']}")
    return metrics


def aggregate(rows, metrics):
    count = len(rows)
    require(count > 0, "cannot aggregate an empty stratum")
    strict = sum(metrics[row["id"]]["strict"] for row in rows)
    choice = sum(metrics[row["id"]]["choice"] for row in rows)
    valid = sum(metrics[row["id"]]["format"] for row in rows)
    return {"questions": count, "strict_correct": strict, "strict_accuracy": strict / count,
            "choice_correct": choice, "choice_accuracy": choice / count,
            "valid_format": valid, "format_fraction": valid / count,
            "gold_option_nll": math.fsum(metrics[row["id"]]["nll"] for row in rows) / count}


def compare_aggregate(path, expected, actual, checks):
    require(set(actual) == set(expected), f"aggregate schema differs: {path}")
    for key, value in expected.items():
        if type(value) is int:
            checks.count(path + "." + key, value, actual[key])
        else:
            checks.number(path + "." + key, value, actual[key])


def paired(rows, pair, reference, *, task_labels=None):
    """Bootstrap source multiplicities, rather than gathering repeated groups."""
    sources = sorted({row["source_group"] for row in rows})
    labels = list(task_labels) if task_labels is not None else ["all"]
    require(len(set(labels)) == len(labels) and bool(labels), "invalid task-macro labels")
    source_index = {name: i for i, name in enumerate(sources)}
    task_index = {name: i for i, name in enumerate(labels)}
    population = np.zeros((len(sources), len(labels)), dtype=np.float64)
    sums = np.zeros((len(sources), len(labels), 3), dtype=np.float64)
    for row in rows:
        source = source_index[row["source_group"]]
        task = task_index[row["task"]] if task_labels is not None else 0
        p, r = pair[row["id"]], reference[row["id"]]
        population[source, task] += 1
        sums[source, task, 0] += r["nll"] - p["nll"]
        sums[source, task, 1] += 100 * (p["strict"] - r["strict"])
        sums[source, task, 2] += 100 * (p["choice"] - r["choice"])
    require(bool((population.sum(axis=0) > 0).all()), "task labels lack raw observations")
    point = np.mean(sums.sum(axis=0) / population.sum(axis=0)[:, None], axis=0)
    draws = np.random.default_rng(SEED).integers(0, len(sources), size=(DRAWS, len(sources)))
    multiplicities = np.array([np.bincount(draw, minlength=len(sources)) for draw in draws], dtype=np.float64)
    sample_counts = multiplicities @ population
    sample_sums = (multiplicities @ sums.reshape(len(sources), -1)).reshape(DRAWS, len(labels), 3)
    valid = np.min(sample_counts, axis=1) > 0
    require(int(valid.sum()) >= DRAWS // 2, "insufficient defined task-macro bootstrap draws")
    sample_means = np.mean(sample_sums[valid] / sample_counts[valid, :, None], axis=1)
    limits = np.quantile(sample_means, [.025, .975], axis=0)
    names = ("nll_gain_reference_minus_pair", "strict_gain_pp", "choice_gain_pp")
    return {"questions": len(rows), "source_clusters": len(sources), "task_macro": task_labels is not None,
            "bootstrap_draws": DRAWS, "defined_draws": int(valid.sum()), "seed": SEED,
            **{name: {"estimate": float(point[i]), "ci95": [float(limits[0, i]), float(limits[1, i])]}
               for i, name in enumerate(names)}}


def compare_paired(path, expected, actual, checks):
    for key in ("questions", "source_clusters", "bootstrap_draws", "defined_draws", "seed"):
        checks.count(path + "." + key, expected[key], actual[key])
    checks.boolean(path + ".task_macro", expected["task_macro"], actual["task_macro"])
    for key in ("nll_gain_reference_minus_pair", "strict_gain_pp", "choice_gain_pp"):
        value, saved = expected[key], actual[key]
        checks.number(path + "." + key + ".estimate", value["estimate"], saved["estimate"])
        require(len(saved["ci95"]) == 2, f"invalid interval: {path}/{key}")
        for i in range(2):
            checks.number(f"{path}.{key}.ci95[{i}]", value["ci95"][i], saved["ci95"][i])


def verify(bundle, checks):
    require(bundle.get("complete") is True and bundle.get("report", {}).get("complete") is True,
            "input bundle and report must both be complete")
    report = bundle["report"]
    require(set(bundle["raw_evidence"]) == set(COHORTS) == set(report["results"]), "cohort schema differs")
    co_primary = {}
    scope_notes = []
    for dataset in COHORTS:
        rows = bundle["raw_evidence"][dataset]
        metrics = score_rows(rows, dataset, checks)
        saved = report["results"][dataset]
        for arm in ARMS:
            compare_aggregate(f"results.{dataset}.arms.{arm}", aggregate(rows, metrics[arm]),
                              arm_value(saved["arms"], arm), checks)
        task_names = sorted({row["task"] for row in rows})
        require(set(saved["by_task"]) == set(task_names), f"reported task strata differ: {dataset}")
        for task in task_names:
            selected = [row for row in rows if row["task"] == task]
            for arm in ARMS:
                compare_aggregate(f"results.{dataset}.by_task.{task}.{arm}", aggregate(selected, metrics[arm]),
                                  arm_value(saved["by_task"][task], arm), checks)
        for reference in ("unary", "marginal"):
            expected = paired(rows, metrics["pair"], metrics[reference])
            compare_paired(f"results.{dataset}.pair_vs.{reference}", expected,
                           arm_value(saved["pair_vs"], reference), checks)
            if dataset == "nextqa":
                co_primary[reference] = expected["nll_gain_reference_minus_pair"]
        # The compact exporter retained observation hashes, not frame arrays.
        # Check histogram arithmetic, while explicitly declining a fresh decode.
        histogram = saved["actual_frame_counts"]
        require(all(str(key).isdigit() and 4 <= int(key) <= 128 and int(key) % 2 == 0 for key in histogram),
                f"invalid reported frame-count labels: {dataset}")
        require(all(type(value) is int and value > 0 for value in histogram.values()), "invalid frame-count totals")
        checks.count(f"results.{dataset}.actual_frame_counts.total", len(rows), sum(histogram.values()))
        if dataset == "ovo":
            for category, group in saved["category_task_macros"].items():
                labels = group["task_labels"]
                require(isinstance(labels, list) and len(set(labels)) == len(labels)
                        and bool(labels) and set(labels).issubset(task_names), "invalid reported OVO category labels")
                selected = [row for row in rows if row["task"] in labels]
                checks.count(f"results.ovo.category_task_macros.{category}.questions", len(selected), group["questions"])
                for arm in ARMS:
                    per_task = [aggregate([row for row in selected if row["task"] == task], metrics[arm]) for task in labels]
                    actual = arm_value(group["arms"], arm)
                    for key in ("strict_accuracy", "choice_accuracy", "gold_option_nll", "format_fraction"):
                        expected = math.fsum(item[key] for item in per_task) / len(labels)
                        checks.number(f"results.ovo.category_task_macros.{category}.arms.{arm}.{key}", expected, actual[key])
                for reference in ("unary", "marginal"):
                    expected = paired(selected, metrics["pair"], metrics[reference], task_labels=labels)
                    compare_paired(f"results.ovo.category_task_macros.{category}.pair_vs.{reference}", expected,
                                   arm_value(group["pair_vs"], reference), checks)
    for reference, expected in co_primary.items():
        saved = arm_value(report["co_primary_nll"]["contrasts"], reference)
        checks.number(f"co_primary_nll.contrasts.{reference}.estimate", expected["estimate"], saved["estimate"])
        for i in range(2):
            checks.number(f"co_primary_nll.contrasts.{reference}.ci95[{i}]", expected["ci95"][i], saved["ci95"][i])
    checks.boolean("co_primary_nll.both_lower_bounds_above_zero",
                   all(value["ci95"][0] > 0 for value in co_primary.values()),
                   report["co_primary_nll"]["both_lower_bounds_above_zero"])
    checks.count("bootstrap.draws", DRAWS, report["bootstrap"]["draws"])
    checks.count("bootstrap.seed", SEED, report["bootstrap"]["seed"])
    checks.number("bootstrap.confidence", .95, report["bootstrap"]["confidence"])
    scope_notes.extend(["All aggregate point scores, task strata and paired intervals were reconstructed from compact raw evidence.",
                        "OVO category membership uses the frozen report's task_labels; no benchmark taxonomy was guessed.",
                        "Observation-hash agreement and frame-histogram arithmetic were checked; frame arrays are absent from this compact export.",
                        "This numeric verifier does not independently decode videos or audit training, checkpoints, or source authenticity."])
    return {"cohort_rows": dict(COHORTS), "raw_arm_predictions": sum(COHORTS.values()) * len(ARMS),
            "bootstrap_algorithm": "NumPy seeded source draws converted to bincount multiplicity matrices; matrix-weighted group totals",
            "scope_notes": scope_notes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Complete evidence JSON compressed with gzip")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    compressed = args.bundle.read_bytes()
    checks = Comparisons()
    audit = {"complete": False, "passed": False, "bundle": str(args.bundle),
             "bundle_sha256": hashlib.sha256(compressed).hexdigest(), "bundle_bytes": len(compressed),
             "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    try:
        bundle = json.loads(gzip.decompress(compressed))
        audit.update(verify(bundle, checks))
        audit.update(complete=True, passed=checks.failures == 0,
                     exported_source_hashes=bundle.get("source_hashes", {}))
    except (ValueError, KeyError, TypeError, IndexError, OSError) as error:
        audit["fatal_error"] = f"{type(error).__name__}: {error}"
    audit.update(checks.output())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_name(args.out.name + ".partial")
    temporary.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.out)
    print(json.dumps({key: audit[key] for key in ("complete", "passed", "bundle_sha256", "failure_count",
                                                   "maximum_report_numeric_error", "maximum_raw_fp32_nll_error")}))
    raise SystemExit(0 if audit["passed"] else 1)


if __name__ == "__main__":
    main()
