"""Independent stdlib-only A100 audit; exports anonymous sufficient statistics.

No project imports. Run only after the frozen controller has completed. This
audits bytes/identities and saved inference, not a second model execution.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re

ARMS = ("F", "T", "S")
RELEASE = "c2559e24575e1d622b9927a4e026388da72442e9be4d45c1575ac5b747ca1669"
FINAL_SHA = "93af868ea9dbdfad1a5a52efde0514929de7f06c1eb6018fb8b61e1dc6839fc6"


def need(condition, code):
    if not condition:
        raise ValueError(code)


def load(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps({k: v for k, v in value.items() if k != "id"},
                                    sort_keys=True).encode()).hexdigest()


def near(left, right):
    return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU_only_required")
    need(not args.out.exists(), "fresh_output_required")
    root, protocol = args.root, load(args.protocol)
    status, final = load(root / "controller-status.json"), load(root / "final-report.json")
    need(status.get("phase") == "complete" and status.get("all_three_CP256") is True
         and status.get("all_six_full_development_populations") is True
         and status.get("source_release") == RELEASE and status.get("partial_quality_read") is False
         and status.get("final_report_sha256") == sha(root / "final-report.json") == FINAL_SHA,
         "completed_exact_final_report_required")
    need(final.get("complete") is True and final.get("all_six_complete_before_quality") is True
         and protocol["source_release"] == final["release_id"] == RELEASE
         and final["protocol_sha256"] == sha(args.protocol)
         and final["script_sha256"] == sha(args.protocol.with_name("final_analysis.py")),
         "frozen_analysis_identity_differs")
    need(protocol["analysis"]["paired_source_cluster_bootstrap"] == {
        "draws": 4000, "seed": 23, "question_weighted": True, "confidence": .95},
        "bootstrap_contract_differs")
    stage = Path(protocol["stage"])
    release = load(stage / "source/ordered-release.json")
    need(release["id"] == identity(release) == RELEASE, "source_release_differs")
    for name, expected in release["source_files"].items():
        relative = Path(name)
        need(not relative.is_absolute() and ".." not in relative.parts
             and sha(stage / "source" / relative) == expected, "source_bytes_differ")
    need(sha(stage / "launch_arm.sh") == protocol["launcher_sha256"], "launcher_differs")
    need(sha(protocol["evaluation"]["media_index"]) == protocol["evaluation"]["media_index_sha256"],
         "media_index_differs")
    audit = load(root / "training-audit-000256.json")
    need(audit.get("complete") is True and audit.get("passed") is True
         and audit.get("target_update") == 256 and audit.get("world_size") == 4
         and audit.get("source_release") == RELEASE
         and audit.get("audit_source_sha256") == sha(args.protocol.with_name("audit_training.py"))
         and all(audit.get(k) is True for k in ("same_initial_LoRA", "T_S_same_initial_adapter",
             "same_complete_schedule", "same_actual_ID_order")), "final_training_audit_required")
    receipts, training, schedule = {}, {}, None
    for arm in ARMS:
        folder = root / "train" / arm
        run, receipt = load(folder / "run.json"), load(folder / "checkpoint-000256/complete.json")
        need(run["id"] == identity(run) and run.get("ordered_release") == release
             and run.get("world_size") == 4 and run["config"].get("ordered_arm") == arm
             and run["config"].get("updates") == receipt.get("update") == 256
             and receipt.get("run") == run["id"] and run.get("manifest_sha256") == protocol["data"]["manifest_sha256"]
             and all(run["initial_checkpoint"].get(k) == v for k, v in protocol["common_parent"].items())
             and all(run["config"].get(k) == v for k, v in {
                 "seed": 17, "accumulation": 4, "microbatch_size": 1, "lr": 2e-5,
                 "ordered_adapter_lr_factor": 50.}.items()), "matched_training_identity_differs")
        need(schedule is None or schedule == run["ordered_schedule_sha256"], "training_order_differs")
        schedule = run["ordered_schedule_sha256"]
        need(schedule == audit["schedule_sha256"], "training_audit_schedule_differs")
        need({"training.pt", "adapter/adapter_config.json", "adapter/adapter_model.safetensors"}
             <= receipt.get("files", {}).keys(), "checkpoint_files_missing")
        for name, expected in receipt["files"].items():
            relative = Path(name)
            need(not relative.is_absolute() and ".." not in relative.parts
                 and sha(folder / "checkpoint-000256" / relative) == expected,
                 "checkpoint_bytes_differ")
        proof = audit["arms"][arm]
        need(proof.get("passed") is True and proof.get("updates") == 256
             and proof.get("presentations") == 4096 and all(proof.get(k) is True for k in (
                 "serialized_parameters_finite", "full_and_group_digests_verified",
                 "four_rank_RNG_states_present", "four_rank_initial_QA_parity",
                 "rank_parameter_equality_enforced_by_pinned_checkpoint_writer"))
             and (arm == "F" or proof.get("individual_adapter_movement_verified") is True)
             and proof["complete_sha256"] == sha(folder / "checkpoint-000256/complete.json"),
             "checkpoint_audit_binding_differs")
        receipts[arm], training[arm] = receipt, run
    datasets, artifact_hashes, total = {}, {}, 0
    for dataset, item in protocol["evaluation"]["datasets"].items():
        manifest = Path(item["manifest"])
        need(sha(manifest) == item["sha256"], "manifest_bytes_differ")
        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        rows = [row for row in rows if row.get("split") == "val"]
        for row in rows:
            row["video"] = str((manifest.parent / row["video"]).resolve())
        ids = [row["id"] for row in rows]
        need(len(ids) == len(set(ids)) == item["questions"], "manifest_coverage_differs")
        by_id = {row["id"]: row for row in rows}
        groups = defaultdict(dict)
        observations = {}
        common = None
        for arm in ARMS:
            folder = root / "eval" / dataset / arm
            run, report = load(folder / "run.json"), load(folder / "report.json")
            need(run["id"] == identity(run) and run.get("release") == release
                 and run.get("protocol") == "ordered-visual-capped-development-eval-v1"
                 and run.get("checkpoint") == receipts[arm] and run.get("training_run") == training[arm]["id"]
                 and run["config"].get("ordered_arm") == arm
                 and len(run.get("ids", [])) == len(set(run.get("ids", []))) == len(ids)
                 and set(run["ids"]) == set(ids)
                 and run.get("manifest_sha256") == item["sha256"] and report.get("completed") is True
                 and report.get("run") == run["id"] and report.get("ordered_arm") == arm
                 and report.get("n") == len(ids), "evaluation_identity_differs")
            shared = [run.get(k) for k in ("ids", "videos", "feature_cache_producer", "model", "backend")]
            need(common is None or shared == common, "matched_evaluation_differs")
            common = shared
            ordered_rows = [by_id[key] for key in run["ids"]]
            names = {hashlib.sha256(key.encode()).hexdigest() + ".json" for key in ids}
            need({p.name for p in (folder / "questions").glob("*.json")} == names, "question_files_differ")
            predictions = [json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines()]
            need([p["id"] for p in predictions] == run["ids"], "prediction_order_or_coverage_differs")
            correct_values, losses = [], []
            for row, prediction in zip(ordered_rows, predictions, strict=True):
                saved = load(folder / "questions" / (hashlib.sha256(row["id"].encode()).hexdigest() + ".json"))
                need(saved == prediction and prediction.get("run") == run["id"]
                     and prediction.get("video") == row["video"] and prediction.get("task") == row.get("task"),
                     "saved_question_prediction_differs")
                logits, gold, response = prediction.get("option_logits"), row.get("answer"), prediction.get("answer")
                need(isinstance(logits, list) and len(logits) == len(row["options"])
                     and type(gold) is int and 0 <= gold < len(logits) and isinstance(response, str)
                     and all(type(v) in (int, float) and math.isfinite(v) for v in logits), "invalid_scores")
                generation = prediction.get("generation", {})
                need(generation.get("response") == response
                     and generation.get("token_ids") == prediction.get("token_ids")
                     and generation.get("max_new_tokens") == 8
                     and isinstance(prediction.get("token_ids"), list) and len(prediction["token_ids"]) <= 8,
                     "raw_generation_receipt_differs")
                if arm == "F":
                    observations[row["id"]] = prediction["observation"]
                else:
                    need(prediction["observation"] == observations[row["id"]], "actual_observations_differ")
                peak = max(logits)
                loss = math.log(sum(math.exp(value - peak) for value in logits)) + peak - logits[gold]
                letter = re.fullmatch(r"\s*([A-Z])[.)]?\s*", response)
                selected = ord(letter.group(1)) - 65 if letter else -1
                correct = selected == gold
                need(prediction.get("metric") == "strict_mc_accuracy" and prediction.get("correct") is correct
                     and prediction.get("choice") == max(range(len(logits)), key=lambda k: logits[k])
                     # Stored option_scores used FP32 torch.log_softmax; the
                     # independent reconstruction uses FP64 math. Match the
                     # frozen saved-score validation tolerance, not the much
                     # tighter FP64 report/replay comparison tolerance.
                     and math.isclose(prediction["gold_option_nll"], loss, rel_tol=1e-6, abs_tol=1e-6),
                     "saved_score_differs")
                source = row.get("source_group") or row["video"]
                need((prediction.get("source_group") or prediction["video"]) == source, "source_group_differs")
                task = row.get("task")
                cell = groups[source].setdefault(task, {"n": 0, "arms": {}})
                if arm == "F":
                    cell["n"] += 1
                arm_cell = cell["arms"].setdefault(arm, {"correct": [], "nll": []})
                arm_cell["correct"].append(int(correct))
                arm_cell["nll"].append(loss)
                correct_values.append(int(correct))
                losses.append(loss)
                total += 1
            accuracy, nll = sum(correct_values) / len(ids), math.fsum(losses) / len(ids)
            need(near(report["strict_accuracy"], accuracy) and near(report["gold_option_nll"], nll)
                 and near(final["per_arm"][dataset][arm]["strict_accuracy_percent"], 100 * accuracy)
                 and near(final["per_arm"][dataset][arm]["option_normalized_gold_NLL"], nll),
                 "final_aggregate_does_not_reproduce")
            artifact_hashes[dataset + "/" + arm] = {name: sha(folder / name)
                for name in ("run.json", "report.json", "predictions.jsonl")}
        anonymous = []
        for index, source in enumerate(sorted(groups)):
            cells = []
            for task, cell in sorted(groups[source].items(), key=lambda pair: json.dumps(pair[0])):
                need(all(len(cell["arms"][arm]["nll"]) == cell["n"] for arm in ARMS), "unpaired_cells")
                cells.append({"task": task, "n": cell["n"], "arms": {
                    arm: {"correct_sum": sum(cell["arms"][arm]["correct"]),
                          "nll_sum": math.fsum(cell["arms"][arm]["nll"])} for arm in ARMS}})
            anonymous.append({"index": index, "tasks": cells})
        datasets[dataset] = {"questions": len(ids), "source_clusters": len(anonymous), "groups": anonymous}
    need(artifact_hashes == final["private_artifact_hashes"] and total == 7254, "final_artifact_binding_differs")
    result = {"complete": True, "passed": True, "anonymous": True,
              "protocol": "ordered-independent-sufficient-statistics-v1", "release_id": RELEASE,
              "final_report_sha256": FINAL_SHA, "frozen_protocol_sha256": sha(args.protocol),
              "training_audit_sha256": sha(root / "training-audit-000256.json"),
              "auditor_sha256": sha(__file__), "private_artifact_hashes": artifact_hashes,
              "raw_prediction_records_recomputed": total, "datasets": datasets,
              "saved_FP32_NLL_vs_recomputed_FP64_tolerance": {"relative": 1e-6, "absolute": 1e-6},
              "source_ids_raw_QA_paths_or_predictions_exported": False,
              "scope": "Saved-inference and byte audit; no repeated model inference; reused development only"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(result, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    print(json.dumps({"complete": True, "passed": True, "records": total,
                      "export_sha256": sha(args.out), "bytes": args.out.stat().st_size}))


if __name__ == "__main__":
    main()
