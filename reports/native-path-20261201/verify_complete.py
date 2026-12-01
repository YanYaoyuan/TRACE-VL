"""Independently reconstruct a complete native-path evidence bundle on CPU.

Dependencies: stdlib and NumPy only. No project scorer/summarizer, model, weights
or remote resources are imported. Source bootstrap draws become multiplicity
matrices, independently of the production repeated-source gather reduction.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import zlib
from pathlib import Path

import numpy as np

SUBJECTS = ("initial_recent", "recent", "full")
COHORTS = {"nextqa": 1744, "ovo": 674}
CONTRASTS = {"training_recent_vs_initial": ("recent", "initial_recent"),
             "history_full_vs_recent": ("full", "recent")}
DRAWS, SEED = 4000, 23
REPORT_TOL, RAW_NLL_TOL = 1e-9, 1e-6


def require(condition, message):
    if not condition:
        raise ValueError(message)


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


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
        if type(actual) not in (int, float) or not math.isfinite(actual):
            self.error(path, expected, actual, "finite numeric value required")
            return
        error = abs(float(actual) - float(expected))
        maximum = self.raw_maximum if raw else self.maximum
        if error > maximum["absolute_error"]:
            maximum.update(absolute_error=error, path=path)
        valid = (math.isclose(float(actual), float(expected), rel_tol=RAW_NLL_TOL, abs_tol=RAW_NLL_TOL)
                 if raw else error <= REPORT_TOL)
        if not valid:
            self.error(path, expected, actual, "raw FP32 NLL tolerance exceeded" if raw else "report FP64 absolute tolerance exceeded")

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
                "report_absolute_tolerance": REPORT_TOL,
                "raw_fp32_nll_relative_tolerance": RAW_NLL_TOL, "raw_fp32_nll_absolute_tolerance": RAW_NLL_TOL,
                "maximum_report_numeric_error": self.maximum, "maximum_raw_fp32_nll_error": self.raw_maximum,
                "failure_count": self.failures, "failure_examples": self.examples}


def score_rows(rows, dataset, subjects, evidence, checks):
    require(len(rows) == COHORTS[dataset] and len({row["id"] for row in rows}) == len(rows),
            "incomplete or duplicate raw cohort: " + dataset)
    metrics = {subject: {} for subject in subjects}
    for row in rows:
        require(all(isinstance(row[name], str) and bool(row[name]) for name in ("id", "source_group", "task")),
                "raw source/task/ID labels must be nonempty strings")
        count, gold = row["option_count"], row["gold"]
        require(type(count) is int and 2 <= count <= 26 and type(gold) is int and 0 <= gold < count,
                "invalid raw options/gold: " + row["id"])
        require(set(row["subjects"]) == set(subjects), "raw subject coverage differs")
        observations, media, frames, spans, queries, recent_prompts = set(), set(), set(), set(), set(), set()
        for subject in subjects:
            item = row["subjects"][subject]
            path = "raw_evidence." + dataset + "." + row["id"] + "." + subject
            require(item["run"] == evidence[dataset + "/" + subject]["run"], "raw run binding differs: " + path)
            require(isinstance(item["answer"], str), "raw answer must be text")
            values = item["option_logits"]
            require(isinstance(values, list) and len(values) == count
                    and all(type(value) in (int, float) and math.isfinite(value) for value in values),
                    "invalid option logits: " + path)
            match = re.fullmatch(r"\s*([A-Z])[.)]?\s*", item["answer"])
            parsed = ord(match[1]) - ord("A") if match else None
            valid = parsed is not None and 0 <= parsed < count
            choice = max(range(count), key=lambda index: values[index])
            maximum = max(values)
            nll = maximum + math.log(math.fsum(math.exp(value - maximum) for value in values)) - values[gold]
            checks.count(path + ".choice", choice, item["choice"])
            checks.number(path + ".gold_option_nll", nll, item["gold_option_nll"], raw=True)
            for name in ("observation_sha256", "video_sha256", "native_input_ids_sha256"):
                require(isinstance(item[name], str) and re.fullmatch(r"[0-9a-f]{64}", item[name]) is not None,
                        "invalid raw observation/media/prompt hash: " + path)
            require(type(item["actual_frames"]) is int and 4 <= item["actual_frames"] <= 128
                    and item["actual_frames"] % 2 == 0
                    and math.isfinite(item["observed_span_seconds"]) and item["observed_span_seconds"] > 0
                    and math.isfinite(item["query_time"]) and item["query_time"] >= 0,
                    "invalid compact frame/time inventory: " + path)
            observations.add(item["observation_sha256"])
            media.add(item["video_sha256"])
            frames.add(item["actual_frames"])
            spans.add(item["observed_span_seconds"])
            queries.add(item["query_time"])
            if subject != "full":
                recent_prompts.add(item["native_input_ids_sha256"])
            metrics[subject][row["id"]] = {"strict": int(valid and parsed == gold), "choice": int(choice == gold),
                                            "format": int(valid), "nll": nll}
        require(all(len(values) == 1 for values in (observations, media, frames, spans, queries, recent_prompts)),
                "exported observed input or recent native prompt differs: " + row["id"])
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
    require(set(actual) == set(expected), "aggregate schema differs: " + path)
    for name, value in expected.items():
        if type(value) is int:
            checks.count(path + "." + name, value, actual[name])
        else:
            checks.number(path + "." + name, value, actual[name])


def paired(rows, alternative, reference, *, labels=None):
    """Seeded source multiplicities times source/task totals, without gathers."""
    sources = sorted({row["source_group"] for row in rows})
    tasks = list(labels) if labels is not None else ["all"]
    require(bool(tasks) and len(set(tasks)) == len(tasks), "invalid macro task labels")
    si, ti = {name: i for i, name in enumerate(sources)}, {name: i for i, name in enumerate(tasks)}
    population = np.zeros((len(sources), len(tasks)), dtype=np.float64)
    sums = np.zeros((len(sources), len(tasks), 3), dtype=np.float64)
    for row in rows:
        source, task = si[row["source_group"]], ti[row["task"]] if labels is not None else 0
        a, r = alternative[row["id"]], reference[row["id"]]
        population[source, task] += 1
        sums[source, task, 0] += r["nll"] - a["nll"]
        sums[source, task, 1] += 100 * (a["strict"] - r["strict"])
        sums[source, task, 2] += 100 * (a["choice"] - r["choice"])
    require(bool((population.sum(0) > 0).all()), "macro labels have no raw examples")
    point = (sums.sum(0) / population.sum(0)[:, None]).mean(0)
    draws = np.random.default_rng(SEED).integers(0, len(sources), size=(DRAWS, len(sources)))
    multiplicities = np.array([np.bincount(draw, minlength=len(sources)) for draw in draws], dtype=np.float64)
    totals = multiplicities @ population
    weighted = (multiplicities @ sums.reshape(len(sources), -1)).reshape(DRAWS, len(tasks), 3)
    valid = (totals > 0).all(1)
    require(int(valid.sum()) >= DRAWS // 2, "insufficient defined task-macro replicates")
    values = (weighted[valid] / totals[valid, :, None]).mean(1)
    limits = np.quantile(values, (.025, .975), axis=0)
    names = ("nll_gain_reference_minus_alternative", "strict_gain_pp", "choice_gain_pp")
    return {"questions": len(rows), "source_clusters": len(sources), "task_macro": labels is not None,
            "bootstrap_draws": DRAWS, "defined_draws": int(valid.sum()), "seed": SEED,
            **{name: {"estimate": float(point[index]), "ci95": [float(limits[0, index]), float(limits[1, index])]}
               for index, name in enumerate(names)}}


def compare_paired(path, expected, actual, checks):
    for name in ("questions", "source_clusters", "bootstrap_draws", "defined_draws", "seed"):
        checks.count(path + "." + name, expected[name], actual[name])
    checks.boolean(path + ".task_macro", expected["task_macro"], actual["task_macro"])
    for name in ("nll_gain_reference_minus_alternative", "strict_gain_pp", "choice_gain_pp"):
        value, saved = expected[name], actual[name]
        checks.number(path + "." + name + ".estimate", value["estimate"], saved["estimate"])
        require(len(saved["ci95"]) == 2, "invalid interval: " + path)
        for index in range(2):
            checks.number(f"{path}.{name}.ci95[{index}]", value["ci95"][index], saved["ci95"][index])


def compare_eval_report(dataset, subject, rows, metrics, actual, checks):
    path = "evaluation_reports." + dataset + "/" + subject
    expected = aggregate(rows, metrics)
    checks.boolean(path + ".completed", True, actual["completed"])
    checks.count(path + ".n", len(rows), actual["n"])
    checks.count(path + ".source_videos", len({row["source_group"] for row in rows}), actual["source_videos"])
    aliases = {"strict_accuracy": "strict_accuracy", "option_accuracy": "choice_accuracy",
               "format_valid_fraction": "format_fraction", "gold_option_nll": "gold_option_nll"}
    for name, key in aliases.items():
        checks.number(path + "." + name, expected[key], actual[name])
    labels = sorted({row["task"] for row in rows})
    require(set(actual["by_task"]) == set(labels), "evaluation task labels differ")
    for task in labels:
        selected = [row for row in rows if row["task"] == task]
        expected = aggregate(selected, metrics)
        checks.count(path + ".by_task." + task + ".n", len(selected), actual["by_task"][task]["n"])
        for name, key in aliases.items():
            checks.number(path + ".by_task." + task + "." + name, expected[key], actual["by_task"][task][name])


def verify(bundle, checks):
    require(bundle.get("complete") is True and bundle.get("report", {}).get("complete") is True
            and bundle.get("status", {}).get("stage") == "completed"
            and bundle.get("inherited_assets", {}).get("complete") is True,
            "bundle/report/controller/inherited assets must all be complete")
    report = bundle["report"]
    require(report["training_audit"].get("passed") is True, "training audit is not complete")
    for arm in ("recent", "full"):
        audit = report["training_audit"]["arms"][arm]
        require(audit.get("passed") is True and audit["checkpoint"]["update"] == 256
                and bool(audit["checkpoint"]["files"]) and audit["added_parameters"] == 0,
                "final256 plain checkpoint audit is incomplete")
    source = bundle["source_identity"]
    require(source.get("weights_exported") is False
            and source["release_id"] == bundle["release"]["id"]
            and source["actual_released_files"] == bundle["release"]["files"]
            and bundle["source_hashes"]["protocol.json"] == report["protocol_sha256"]
            and bundle["source_hashes"]["summarize.py"] == report["summarizer_sha256"],
            "exported source/protocol identity links differ")
    require(set(bundle["raw_evidence"]) == set(COHORTS) == set(report["results"]), "cohort schema differs")
    include_unary = "datasets" in report["optional_t2_unary"]
    checks.boolean("source_identity.old_unary_included", include_unary, source["old_unary_included"])
    if include_unary:
        require(set(report["optional_t2_unary"]["datasets"]) == set(COHORTS), "secondary cohort coverage differs")
    subjects = (*SUBJECTS, "unary") if include_unary else SUBJECTS
    evidence = bundle["prediction_hashes"]
    require(set(evidence) == {dataset + "/" + subject for dataset in COHORTS for subject in subjects},
            "prediction hash coverage differs")
    require(set(bundle["evaluation_reports"]) == {dataset + "/" + subject for dataset in COHORTS for subject in SUBJECTS},
            "six evaluation markers required")
    primary, secondary = {}, {}
    for dataset, count in COHORTS.items():
        rows = bundle["raw_evidence"][dataset]
        manifest = bundle["manifests"][dataset]
        require(manifest["ordered_ids_sha256"] == object_sha([row["id"] for row in rows])
                and manifest["sha256"] == bundle["protocol"]["evaluation"][dataset]["sha256"],
                "raw ordered IDs or frozen manifest binding differs")
        checks.count("manifests." + dataset + ".questions", count, manifest["questions"])
        for subject in SUBJECTS:
            key = dataset + "/" + subject
            bound = report["prediction_evidence"][key]
            for name in ("run", "run_sha256", "predictions_sha256"):
                require(bound[name] == evidence[key][name], "prediction evidence link differs: " + key)
            for name, suffix in (("run_sha256", "run.json"), ("predictions_sha256", "predictions.jsonl"), ("report_sha256", "report.json")):
                require(evidence[key][name] == bundle["source_hashes"]["eval/" + key + "/" + suffix],
                        "actual-root prediction/source hash differs: " + key)
        metrics = score_rows(rows, dataset, subjects, evidence, checks)
        saved = report["results"][dataset]
        require(set(saved["subjects"]) == set(SUBJECTS) and set(saved["contrasts"]) == set(CONTRASTS),
                "primary subject/contrast schema differs")
        for subject in SUBJECTS:
            compare_aggregate("results." + dataset + ".subjects." + subject,
                              aggregate(rows, metrics[subject]), saved["subjects"][subject], checks)
            compare_eval_report(dataset, subject, rows, metrics[subject], bundle["evaluation_reports"][dataset + "/" + subject], checks)
        labels = sorted({row["task"] for row in rows})
        require(set(saved["by_task"]) == set(labels), "reported task strata differ: " + dataset)
        for task in labels:
            selected = [row for row in rows if row["task"] == task]
            require(set(saved["by_task"][task]) == set(SUBJECTS), "task subject coverage differs")
            for subject in SUBJECTS:
                compare_aggregate("results." + dataset + ".by_task." + task + "." + subject,
                                  aggregate(selected, metrics[subject]), saved["by_task"][task][subject], checks)
        primary[dataset] = {}
        for name, (alternative, reference) in CONTRASTS.items():
            expected = paired(rows, metrics[alternative], metrics[reference])
            compare_paired("results." + dataset + ".contrasts." + name, expected, saved["contrasts"][name], checks)
            primary[dataset][name] = expected
        histogram = {}
        for row in rows:
            key = str(row["subjects"]["recent"]["actual_frames"])
            histogram[key] = histogram.get(key, 0) + 1
        require(set(histogram) == set(saved["actual_frame_counts"]), "reported frame-count labels differ")
        for key, count in histogram.items():
            checks.count("results." + dataset + ".actual_frame_counts." + key, count, saved["actual_frame_counts"][key])
        if dataset == "ovo":
            for category, group in saved["category_task_macros"].items():
                tasks = group["task_labels"]
                require(isinstance(tasks, list) and bool(tasks) and len(set(tasks)) == len(tasks)
                        and set(tasks).issubset(labels), "invalid OVO category task labels")
                selected = [row for row in rows if row["task"] in tasks]
                require(set(group["subjects"]) == set(SUBJECTS) and set(group["contrasts"]) == set(CONTRASTS),
                        "category subject/contrast schema differs")
                for subject in SUBJECTS:
                    scores = [aggregate([row for row in selected if row["task"] == task], metrics[subject]) for task in tasks]
                    for key in ("strict_accuracy", "choice_accuracy", "gold_option_nll", "format_fraction"):
                        expected = math.fsum(item[key] for item in scores) / len(tasks)
                        checks.number("results.ovo.category_task_macros." + category + ".subjects." + subject + "." + key,
                                      expected, group["subjects"][subject][key])
                for name, (alternative, reference) in CONTRASTS.items():
                    expected = paired(selected, metrics[alternative], metrics[reference], labels=tasks)
                    compare_paired("results.ovo.category_task_macros." + category + ".contrasts." + name,
                                   expected, group["contrasts"][name], checks)
        if include_unary:
            optional = report["optional_t2_unary"]["datasets"][dataset]
            require(optional["predictions_sha256"] == evidence[dataset + "/unary"]["predictions_sha256"],
                    "secondary prediction hash differs")
            compare_aggregate("optional_t2_unary.datasets." + dataset + ".unary",
                              aggregate(rows, metrics["unary"]), optional["unary"], checks)
            secondary[dataset] = paired(rows, metrics["unary"], metrics["recent"])
            compare_paired("optional_t2_unary.datasets." + dataset + ".unary_vs_recent",
                           secondary[dataset], optional["unary_vs_recent"], checks)
    checks.count("bootstrap.draws", DRAWS, report["bootstrap"]["draws"])
    checks.count("bootstrap.seed", SEED, report["bootstrap"]["seed"])
    checks.number("bootstrap.confidence", .95, report["bootstrap"]["confidence"])
    require(report["bootstrap"]["unit"] == "source-video", "bootstrap cluster unit differs")
    return {"cohort_rows": dict(COHORTS), "raw_subject_predictions": sum(COHORTS.values()) * len(subjects),
            "reconstructed_primary": primary, "reconstructed_optional_unary_vs_recent": secondary,
            "bootstrap_algorithm": "Seeded source draws converted to bincount multiplicity matrices; matrix-weighted task/group totals",
            "scope_notes": ["All reported subject aggregates, task/category scores and primary/secondary paired intervals reconstructed from raw answers and logits.",
                            "Positive NLL means reference minus alternative: initial-minus-R, R-minus-F, or optional R-minus-S.",
                            "Category membership uses frozen task_labels; no benchmark taxonomy was guessed.",
                            "Compact observation/media/prompt hashes, actual frame inventories and source identity links checked; no fresh video decode or checkpoint-weight audit on this verifier host.",
                            "Numeric consistency and exported identity links do not establish independent source authenticity, official benchmark validity, or architecture novelty."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    checks = Comparisons()
    audit = {"complete": False, "passed": False, "bundle": str(args.bundle),
             "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    try:
        compressed = args.bundle.read_bytes()
        audit.update(bundle_sha256=hashlib.sha256(compressed).hexdigest(), bundle_bytes=len(compressed))
        bundle = json.loads(gzip.decompress(compressed))
        audit.update(verify(bundle, checks))
        audit.update(complete=True, passed=checks.failures == 0,
                     exported_source_hashes=bundle.get("source_hashes", {}),
                     exported_source_identity=bundle.get("source_identity", {}))
    except (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError, zlib.error) as error:
        audit["fatal_error"] = f"{type(error).__name__}: {error}"
    audit.update(checks.output())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_name(args.out.name + ".partial")
    temporary.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.out)
    print(json.dumps({name: audit[name] for name in ("complete", "passed", "failure_count",
          "maximum_report_numeric_error", "maximum_raw_fp32_nll_error")}), flush=True)
    raise SystemExit(0 if audit["passed"] else 1)


if __name__ == "__main__":
    main()
