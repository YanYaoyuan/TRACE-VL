"""Audit and summarize the complete, fixed-final T2 quick comparison.

This script does not inspect partial prediction/metric histories. All six
development evaluations and three final checkpoints must first be complete.
No model inference or weight modification is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path


ARMS = ("pair", "unary", "marginal")
DATASETS = {"nextqa": (1744, "6acb39f456bec3513b4b61d6d073f2f0f12de8056b86cf6b6b400a16a55f17ac"),
            "ovo": (674, "5f196abfa6f1515f16924f96ce63434fca98009886bce63e25b60099a5ac6c54")}
DRAWS, SEED = 4000, 23


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def completion_gate(root):
    """Check completion markers for ALL arms before opening any histories."""
    missing = []
    for arm in ARMS:
        for name in ("run.json", "initialization.json", "metrics.jsonl", "checkpoint-000256/complete.json"):
            path = root / "train" / arm / name
            if not path.is_file():
                missing.append(str(path))
    for dataset in DATASETS:
        for arm in ARMS:
            folder = root / "eval" / dataset / arm
            for name in ("run.json", "predictions.jsonl", "report.json"):
                if not (folder / name).is_file():
                    missing.append(str(folder / name))
    require(not missing, "All-arm completion gate held; missing files: " + ", ".join(missing[:12]))
    failures = []
    # Parsing a completion report is only a gate here: no scores are accessed.
    for dataset, (count, _) in DATASETS.items():
        for arm in ARMS:
            report = read(root / "eval" / dataset / arm / "report.json")
            if report.get("completed") is not True or report.get("n") != count:
                failures.append(f"{dataset}/{arm}")
    for arm in ARMS:
        marker = read(root / "train" / arm / "checkpoint-000256/complete.json")
        if marker.get("update") != 256 or not marker.get("files"):
            failures.append(f"train/{arm}/final256")
    require(not failures, "All-arm completion gate held: " + ", ".join(failures))


def finite_positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def audit_training(root, package):
    import torch
    from trace_vl.core_vlm.data import read_split
    from trace_vl.core_vlm.train import checked_checkpoint

    qualification = read(root / "qualification.json")
    require(qualification.get("complete") is True, "TRAIN qualification incomplete")
    require(qualification.get("eligible_questions") == 2418
            and qualification.get("eligible_sources") == 833, "realized TRAIN population differs")
    expected_schedule = read(root / "schedule.json")
    require(sha(root / "schedule.json") == qualification["schedule_sha256"], "qualified schedule changed")
    reference, receipts, audit, train_rows = None, {}, {}, None
    initial_lora, initial_reader, origin = None, None, None
    common_code, common_model = None, None
    for arm in ARMS:
        folder = root / "train" / arm
        run = read(folder / "run.json")
        config = run["config"]
        require(config.get("side_attention") == arm and run.get("world_size") == 4,
                f"training arm/world differs: {arm}")
        require(config["updates"] == 256 and config["steps"] == 64
                and config["accumulation"] * config.get("microbatch_size", 1) * 4 == 16
                and config["pixels"] == 65536 and config["rank"] == 8
                and config["recent_dense_steps"] == 2, f"training budget differs: {arm}")
        require(sha(config["manifest"]) == run["manifest_sha256"] == qualification["manifest_sha256"],
                f"TRAIN manifest changed: {arm}")
        rows = sorted(read_split(Path(config["manifest"]), "train"), key=lambda row: row["id"])
        require(len(rows) == 2418 and len({r.get("source_group", r["video"]) for r in rows}) == 833,
                f"TRAIN source population differs: {arm}")
        require(run["ids"] == [r["id"] for r in rows], f"TRAIN IDs differ: {arm}")
        if train_rows is None:
            train_rows = rows
        else:
            require(rows == train_rows, f"TRAIN rows differ between arms: {arm}")
        if common_code is None:
            common_code, common_model = run["code"], run["model"]
        else:
            require(run["code"] == common_code and run["model"] == common_model,
                    f"training source/base hashes differ: {arm}")
        for name, expected in run["code"].items():
            require(sha(package / name) == expected, f"executed training source changed: {name}")
        checkpoint = folder / "checkpoint-000256"
        receipt = checked_checkpoint(checkpoint, run["id"])
        state = torch.load(checkpoint / "training.pt", map_location="cpu", weights_only=True)
        metrics = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines() if line.strip()]
        require(state["metrics"] == metrics and state["update"] == 256
                and len(state["rng"]) == 4 and len(metrics) == 256,
                f"checkpoint/log/RNG completion differs: {arm}")
        require([entry["update"] for entry in metrics] == list(range(1, 257)), f"update coverage differs: {arm}")
        initialization = read(folder / "initialization.json")
        require(initialization["run"] == run["id"], f"initialization run differs: {arm}")
        reader = initialization["parameter_groups"]["temporal"]
        if initial_lora is None:
            initial_lora = initialization["lora_sha256"]
            initial_reader = reader
            origin = run["initial_checkpoint"]
        else:
            require(initialization["lora_sha256"] == initial_lora and reader == initial_reader
                    and run["initial_checkpoint"] == origin, f"common initialization differs: {arm}")
        require(origin is not None, "T2 common Plain128 initialization is missing")
        for key in ("run", "update", "adapter_sha256", "files"):
            require(origin[key] == qualification["common_initialization"][key],
                    f"initialization differs from the qualified Plain128 checkpoint: {arm}/{key}")
        schedule = []
        exposed = []
        for entry in metrics:
            require(entry["effective_batch_size"] == 16 and entry["side_attention"] == arm,
                    f"realized batch/arm differs: {arm}/{entry['update']}")
            ids = entry["question_ids_by_rank"]
            require(len(ids) == 4 and all(len(rank) == 4 for rank in ids), "rank QA coverage differs")
            exposed.extend(qid for rank in ids for qid in rank)
            for key in ("loss", "answer_ce", "lr", "side_learning_rate", "seconds_per_update",
                        "lora_gradient_norm_after_clip", "reader_gradient_norm_after_clip",
                        "lora_parameter_update_l2", "reader_parameter_update_l2"):
                require(finite_positive(entry[key]), f"nonfinite/zero real training metric: {arm}/{key}")
            require(math.isclose(entry["side_learning_rate"], entry["lr"] * config["side_lr_factor"], rel_tol=1e-12),
                    f"reader LR differs: {arm}")
            inner = entry.get("temporal_inner_gradient_norms_after_clip", {})
            require(bool(inner), f"reader inner-gradient audit missing: {arm}")
            if entry["update"] >= 2:
                require(all(finite_positive(value) for value in inner.values()),
                        f"reader inner gradient absent after warm-up: {arm}/{entry['update']}")
            schedule.append((ids, entry["lr"], entry["side_learning_rate"], entry["answer_tokens"],
                             entry["teacher_questions"], entry["visual_tokens"], entry["dense_visual_tokens"]))
        require([entry[0] for entry in schedule] == expected_schedule, f"realized QA schedule changed: {arm}")
        require(len(exposed) == 4096 and len(set(exposed)) == 2418
                and set(exposed) == set(run["ids"]), f"QA presentations differ: {arm}")
        if reference is None:
            reference = schedule
        else:
            require(schedule == reference, f"matched QA/token/LR schedule differs: {arm}")
        receipts[arm] = receipt
        audit[arm] = {"passed": True, "run": run["id"], "checkpoint": str(checkpoint),
            "updates": 256, "qa_presentations": 4096, "distinct_QAs": 2418, "repeat_presentations": 1678,
            "sources": 833, "initial_lora_sha256": initialization["lora_sha256"],
            "initial_reader": reader, "initial_checkpoint": origin,
            "trainable_parameters": initialization["trainable_parameters"],
            "sum_training_update_seconds": sum(entry["seconds_per_update"] for entry in metrics),
            "peak_allocated_gib": max(entry["peak_allocated_gib_max"] for entry in metrics),
            "minimum_reader_gradient_update2plus": min(entry["reader_gradient_norm_after_clip"] for entry in metrics[1:]),
            "minimum_reader_parameter_update_l2": min(entry["reader_parameter_update_l2"] for entry in metrics),
            "metrics_sha256": sha(folder / "metrics.jsonl"), "run_sha256": sha(folder / "run.json"),
            "checkpoint_complete_sha256": sha(checkpoint / "complete.json")}
        del state
    return {"passed": True, "arms": audit, "source_code": common_code,
            "model": common_model, "schedule_sha256": sha(root / "schedule.json"),
            "qualification_sha256": sha(root / "qualification.json")}, receipts, train_rows


def audit_evaluations(root, package, training_audit, checkpoints, train_rows):
    from trace_vl.core_vlm.control import score_answer
    from trace_vl.core_vlm.data import read_split

    collections, evidence = {}, {}
    protocol = read(root / "protocol.json")
    common_eval_code = None
    for dataset, (count, expected_hash) in DATASETS.items():
        manifest = Path(protocol["evaluation"][dataset]["manifest"])
        require(sha(manifest) == expected_hash, f"frozen development manifest differs: {dataset}")
        rows = read_split(manifest, "val")
        require(len(rows) == count, f"development count differs: {dataset}")
        expected_ids = {row["id"] for row in rows}
        arms, shared_videos, observations = {}, None, None
        for arm in ARMS:
            folder = root / "eval" / dataset / arm
            run = read(folder / "run.json")
            require(run["manifest_sha256"] == expected_hash and set(run["ids"]) == expected_ids
                    and len(run["ids"]) == count, f"evaluation cohort differs: {dataset}/{arm}")
            require(run["checkpoint"] == checkpoints[arm] and run["model"] == training_audit["model"],
                    f"evaluation checkpoint/base differs: {dataset}/{arm}")
            require(run["config"]["steps"] == 64 and run["config"]["pixels"] == 65536
                    and run["config"]["max_new_tokens"] == 8 and run["config"].get("limit", 0) == 0,
                    f"evaluation budget/coverage differs: {dataset}/{arm}")
            if common_eval_code is None:
                common_eval_code = run["code"]
            else:
                require(run["code"] == common_eval_code, "evaluation source hashes differ")
            for name, expected in run["code"].items():
                require(sha(package / name) == expected, f"executed evaluation source changed: {name}")
                if name in training_audit["source_code"]:
                    require(expected == training_audit["source_code"][name], f"training/evaluation producer differs: {name}")
            if shared_videos is None:
                shared_videos = run["videos"]
            else:
                require(run["videos"] == shared_videos, f"evaluation media differ: {dataset}/{arm}")
            train_hashes = set(training_audit["arms"][arm].get("media_hashes", []))
            # Actual training run records pin media hashes; never compare labels.
            train_run = read(root / "train" / arm / "run.json")
            train_hashes.update(train_run["videos"].values())
            require(not train_hashes.intersection(run["videos"].values()), "exact-byte TRAIN/development overlap")
            predictions = [json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines() if line.strip()]
            found = {item["id"]: item for item in predictions}
            require(len(predictions) == len(found) == count and set(found) == expected_ids,
                    f"prediction coverage differs: {dataset}/{arm}")
            current_observations = {}
            for row in rows:
                item = found[row["id"]]
                require(item["run"] == run["id"] and item["video"] == row["video"], "prediction identity differs")
                observation = item["observation"]
                require(observation["video_sha256"] == run["videos"][row["video"]], "observed media identity differs")
                indices, times = observation["frame_indices"], observation["frame_times"]
                flat = [float(t) for pair in times for t in pair]
                require(4 <= len(indices) <= 128 and len(indices) % 2 == 0
                        and len(set(indices)) == len(indices) == len(flat)
                        and all(a < b for a, b in zip(flat, flat[1:]))
                        and max(flat) <= observation["query_time"], "noncausal/repeated/invalid capped observation")
                proof = item["architecture"]
                require(proof.get("carried_lm_state") is False
                        and proof["observed_blocks"] * 2 == len(indices), "T2 observation scope differs")
                current_observations[row["id"]] = {"observation": observation,
                    "bank_indices": proof["bank_selected_step_indices"],
                    "bank_midpoints": proof["bank_block_midpoints"],
                    "lm_prefix_frame_times": proof["lm_prefix_frame_times"],
                    "insertion_layers": proof["insertion_layers"]}
            if observations is None:
                observations = current_observations
            else:
                require(current_observations == observations, f"observations/native prompts/bank addressing differ: {dataset}/{arm}")
            arms[arm] = found
            evidence[f"{dataset}/{arm}"] = {"run_sha256": sha(folder / "run.json"),
                "predictions_sha256": sha(folder / "predictions.jsonl"), "run": run["id"],
                "media_identity_sha256": hashlib.sha256(json.dumps(run["videos"], sort_keys=True).encode()).hexdigest()}
        collections[dataset] = {"rows": rows, "arms": arms, "observations": observations}
    # All six ID/media/observation/source gates above must pass before any gold
    # answer, prediction correctness or NLL is inspected.
    for group in collections.values():
        for arm in ARMS:
            found = group["arms"][arm]
            metrics = {}
            for row in group["rows"]:
                item = found[row["id"]]
                values = item["option_logits"]
                require(len(values) == len(row["options"]) and all(math.isfinite(v) for v in values), "invalid option logits")
                choice = max(range(len(values)), key=values.__getitem__)
                maximum = max(values)
                nll = math.log(math.fsum(math.exp(v - maximum) for v in values)) + maximum - values[row["answer"]]
                require(choice == item["choice"] and math.isclose(nll, item["gold_option_nll"], rel_tol=1e-6, abs_tol=1e-6),
                        "saved choice/NLL do not reproduce from raw option logits")
                score = score_answer(item["answer"], row)
                metrics[row["id"]] = {"strict": int(score["correct"]),
                    "choice": int(choice == row["answer"]), "format": int(score["parsed"] is not None), "nll": nll}
            group["arms"][arm] = metrics
    return collections, evidence


def aggregate(rows, metrics):
    n = len(rows)
    return {"questions": n, "strict_correct": sum(metrics[r["id"]]["strict"] for r in rows),
            "strict_accuracy": sum(metrics[r["id"]]["strict"] for r in rows) / n,
            "choice_correct": sum(metrics[r["id"]]["choice"] for r in rows),
            "choice_accuracy": sum(metrics[r["id"]]["choice"] for r in rows) / n,
            "valid_format": sum(metrics[r["id"]]["format"] for r in rows),
            "format_fraction": sum(metrics[r["id"]]["format"] for r in rows) / n,
            "gold_option_nll": statistics.mean(metrics[r["id"]]["nll"] for r in rows)}


def paired(rows, pair, reference, *, macro=False):
    """Source-cluster percentile bootstrap; preserve per-QA or task-macro weight."""
    import numpy as np

    sources = sorted({r.get("source_group", r["video"]) for r in rows})
    tasks = sorted({r.get("task", "unspecified") for r in rows}) if macro else ["all"]
    source_index = {value: i for i, value in enumerate(sources)}
    task_index = {value: i for i, value in enumerate(tasks)}
    sums = np.zeros((len(sources), len(tasks), 3), dtype=np.float64)
    counts = np.zeros((len(sources), len(tasks)), dtype=np.float64)
    for row in rows:
        i = source_index[row.get("source_group", row["video"])]
        j = task_index[row.get("task", "unspecified")] if macro else 0
        p, r = pair[row["id"]], reference[row["id"]]
        sums[i, j] += (r["nll"] - p["nll"], 100 * (p["strict"] - r["strict"]),
                       100 * (p["choice"] - r["choice"]))
        counts[i, j] += 1
    point = (sums.sum(0) / counts.sum(0)[:, None]).mean(0)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(sources), size=(DRAWS, len(sources)))
    draw_counts = counts[draws].sum(1)
    valid = (draw_counts > 0).all(1)
    require(int(valid.sum()) >= DRAWS // 2, "too few defined source-cluster task-macro replicates")
    values = (sums[draws[valid]].sum(1) / draw_counts[valid, :, None]).mean(1)
    bounds = np.quantile(values, (.025, .975), axis=0)
    labels = ("nll_gain_reference_minus_pair", "strict_gain_pp", "choice_gain_pp")
    return {"questions": len(rows), "source_clusters": len(sources), "task_macro": macro,
            "bootstrap_draws": DRAWS, "defined_draws": int(valid.sum()), "seed": SEED,
            "method": "source-cluster percentile95%; per-question weighted" if not macro
                      else "source-cluster percentile95%; equal mean over original task labels; undefined draws excluded",
            **{name: {"estimate": float(point[i]), "ci95": [float(bounds[0, i]), float(bounds[1, i])]}
               for i, name in enumerate(labels)}}


def results(collections):
    from trace_vl.core_vlm.score_ovo import BACKWARD, REALTIME

    summary = {}
    for dataset, group in collections.items():
        rows, arms = group["rows"], group["arms"]
        item = {"arms": {arm: aggregate(rows, arms[arm]) for arm in ARMS},
                "pair_vs": {reference: paired(rows, arms["pair"], arms[reference])
                            for reference in ("unary", "marginal")},
                "by_task": {task: {arm: aggregate([r for r in rows if r.get("task") == task], arms[arm])
                                   for arm in ARMS} for task in sorted({r.get("task") for r in rows})}}
        observations = group["observations"]
        item["actual_frame_counts"] = dict(Counter(len(observations[r["id"]]["observation"]["frame_indices"]) for r in rows))
        if dataset == "ovo":
            item["category_task_macros"] = {}
            for name, tasks in (("backward", BACKWARD), ("realtime", REALTIME)):
                selected = [r for r in rows if r.get("task") in tasks]
                present = sorted({r["task"] for r in selected})
                if not selected:
                    continue
                per_arm = {}
                for arm in ARMS:
                    task_values = [aggregate([r for r in selected if r["task"] == task], arms[arm]) for task in present]
                    per_arm[arm] = {key: statistics.mean(t[key] for t in task_values)
                                    for key in ("strict_accuracy", "choice_accuracy", "gold_option_nll", "format_fraction")}
                item["category_task_macros"][name] = {"task_labels": present, "questions": len(selected),
                    "arms": per_arm, "pair_vs": {reference: paired(selected, arms["pair"], arms[reference], macro=True)
                                                 for reference in ("unary", "marginal")}}
        summary[dataset] = item
    return summary


def render(report):
    lines = ["# T2 quick128: complete fixed-final development results", "",
             "All three final256 training runs and all six complete evaluations passed the common-input gate before scoring.", "",
             "Training uses 2,418 distinct TRAIN QAs from 833 source videos. Each arm receives 4,096 additional QA presentations over 256 updates; 1,678 presentations repeat an already used QA. All arms inherit the same Plain128 LoRA and train new readers plus LM LoRA.", "",
             "Observations are up to128 distinct real frames uniformly sampled from the complete declared causal source prefix. This is an offline sampled-prefix architecture pilot, not continuous2fps ingestion, persistent LM state, or a final official benchmark evaluation.", ""]
    for dataset in DATASETS:
        item = report["results"][dataset]
        lines.extend([f"## {dataset}", "", "| Arm | Strict correct | Strict % | Choice correct | Choice % | Valid format | Gold-option NLL |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for arm in ARMS:
            value = item["arms"][arm]
            lines.append(f"| {arm} | {value['strict_correct']}/{value['questions']} | {100*value['strict_accuracy']:.3f} | {value['choice_correct']}/{value['questions']} | {100*value['choice_accuracy']:.3f} | {value['valid_format']}/{value['questions']} | {value['gold_option_nll']:.6f} |")
        lines.extend(["", "Positive NLL gain means the pair reader has lower gold-option NLL. Accuracy differences are pair minus reference, in percentage points.", "",
                      "| Reference | NLL gain [95% CI] | Strict gain pp [95% CI] | Choice gain pp [95% CI] |",
                      "| --- | ---: | ---: | ---: |"])
        for reference, value in item["pair_vs"].items():
            cells = []
            for key in ("nll_gain_reference_minus_pair", "strict_gain_pp", "choice_gain_pp"):
                contrast = value[key]
                cells.append(f"{contrast['estimate']:+.5f} [{contrast['ci95'][0]:+.5f}, {contrast['ci95'][1]:+.5f}]")
            lines.append(f"| {reference} | " + " | ".join(cells) + " |")
        lines.extend(["", f"Actual frame-count inventory: {json.dumps(item['actual_frame_counts'], sort_keys=True)}.", ""])
        if dataset == "ovo":
            lines.extend(["Available OVO category task macros are reported separately; no official overall score is constructed.", "",
                          "| Category | Arm | Strict macro % | Choice macro % | Gold-option NLL macro |",
                          "| --- | --- | ---: | ---: | ---: |"])
            for category, values in item["category_task_macros"].items():
                for arm, value in values["arms"].items():
                    lines.append(f"| {category} | {arm} | {100*value['strict_accuracy']:.3f} | {100*value['choice_accuracy']:.3f} | {value['gold_option_nll']:.6f} |")
            lines.extend(["", "| Category | Reference | NLL macro gain [95% CI] | Strict macro gain pp [95% CI] |",
                          "| --- | --- | ---: | ---: |"])
            for category, values in item["category_task_macros"].items():
                for reference, contrast in values["pair_vs"].items():
                    cells = []
                    for key in ("nll_gain_reference_minus_pair", "strict_gain_pp"):
                        value = contrast[key]
                        cells.append(f"{value['estimate']:+.5f} [{value['ci95'][0]:+.5f}, {value['ci95'][1]:+.5f}]")
                    lines.append(f"| {category} | {reference} | " + " | ".join(cells) + " |")
            lines.extend(["", "Per-task raw counts and all auxiliary intervals are retained in final_report.json.", ""])
    decision = report["co_primary_nll"]
    lines.extend(["## Interpretation", "", f"Both NExT-QA co-primary NLL intervals favor pair: **{decision['both_lower_bounds_above_zero']}**.",
                  "P−unary asks whether the complete pair-reader variant improves on the ordinary reader. P−marginal isolates joint value interaction beyond shared pair addressing. These are distinct claims. Nonzero gradients and successful execution alone establish neither.", "",
                  "These repeatedly used development cohorts and one-seed short training run cannot establish novelty, broad generalization, or continuous streaming memory. Strict and choice results are co-reported so output-format learning is not presented as a large understanding gain. No automatic training expansion is authorized by this report.", "",
                  "## Integrity and cost", "", "All checkpoint files, initial tensors, realized QA/LR schedules, active reader gradients from update2 onward, parameter movement, media identities and matching native observations were audited. Prediction/source hashes are in final_report.json.", "",
                  "| Arm | Update wall seconds | Peak allocated GiB/rank | Trainable parameters |", "| --- | ---: | ---: | ---: |"])
    for arm, value in report["training_audit"]["arms"].items():
        lines.append(f"| {arm} | {value['sum_training_update_seconds']:.2f} | {value['peak_allocated_gib']:.3f} | {value['trainable_parameters']:,} |")
    lines.extend(["", "Update wall totals include each arm's realized preparation/cache work. They are not isolated module-throughput measurements; cold-cache construction and warm reuse differ.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    completion_gate(root)
    source = (args.source or root / "source").resolve()
    sys.path.insert(0, str(source / "src"))
    package = source / "src/trace_vl/core_vlm"
    require(package.is_dir(), "executed source snapshot is unavailable")
    training, checkpoints, train_rows = audit_training(root, package)
    collections, evidence = audit_evaluations(root, package, training, checkpoints, train_rows)
    computed = results(collections)
    co_primary = {reference: computed["nextqa"]["pair_vs"][reference]["nll_gain_reference_minus_pair"]
                  for reference in ("unary", "marginal")}
    report = {"complete": True, "protocol": "TRACE-VL-T2-quick128-fullprefix-complete-v1",
              "scope": "Offline sampled full-prefix development pilot, not continuous LM streaming or official scores",
              "training_audit": training, "prediction_evidence": evidence, "results": computed,
              "co_primary_nll": {"contrasts": co_primary,
                  "both_lower_bounds_above_zero": all(value["ci95"][0] > 0 for value in co_primary.values()),
                  "interpretation": "Exploratory one-seed development evidence; no automatic expansion"},
              "bootstrap": {"draws": DRAWS, "seed": SEED, "confidence": .95, "unit": "source-video"},
              "summarizer_sha256": sha(Path(__file__)), "protocol_sha256": sha(root / "protocol.json")}
    from trace_vl.v3.run_io import atomic_text
    atomic_text(root / "final_report.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
    atomic_text(root / "RESULTS.md", render(report))
    print(json.dumps({"complete": True, "root": str(root), "co_primary_nll": report["co_primary_nll"]}), flush=True)


if __name__ == "__main__":
    main()
