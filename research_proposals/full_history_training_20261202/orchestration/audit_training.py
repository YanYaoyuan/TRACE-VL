"""A100 CPU-only audit of both real four-rank continuation checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

from controller import ARMS, digest, need, read, sha, write


def finite(value, torch):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite(item, torch) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(item, torch) for item in value)
    return not isinstance(value, float) or math.isfinite(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--target", type=int, choices=(2, 256), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU_only_audit_required")
    protocol = read(args.protocol)
    sys.path.insert(0, str(Path(protocol["source_root"]) / "src"))
    import torch
    from trace_vl.core_vlm.native_calibration_evaluate import load_training
    from trace_vl.core_vlm.train import parameter_groups, sample_indices, tensor_digest

    release = read(Path(protocol["source_root"]) / "full-history-release.json")
    need(sha(Path(protocol["source_root"]) / "full-history-release.json") == protocol["model_release_sha256"]
         and release["id"] == digest({k: v for k, v in release.items() if k != "id"}), "exact_model_release_required")
    expected = protocol["training"]
    shared_schedule, actual_order, results = None, None, {}
    for arm in ARMS:
        folder = args.root / "train" / arm
        checkpoint = folder / f"checkpoint-{args.target:06d}"
        training, receipt = load_training(checkpoint)
        cfg = training["config"]
        need(training.get("protocol") == protocol["protocol"] and training.get("full_history_release") == release
             and cfg.get("full_history_arm") == arm and training.get("world_size") == 4
             and all(cfg.get(key) == expected[key] for key in ("updates", "accumulation", "microbatch_size", "seed", "lr", "steps", "pixels"))
             and cfg.get("rank") == 8 and cfg.get("mode") == ("full" if arm == "full" else "grid")
             and cfg.get("recent_dense_steps") == (0 if arm == "full" else 2)
             and cfg.get("native_prefix") == "all" and cfg.get("temporal") == "none"
             and cfg.get("native_calibration") == "none" and cfg.get("side_attention") == "none"
             and not cfg.get("preservation_teacher", False)
             and training.get("manifest_sha256") == expected["manifest_sha256"], "real_matched_four_rank_training_required")
        parent = training.get("initial_checkpoint", {})
        need(all(parent.get(key) == value for key, value in protocol["common_parent"].items()
                 if key != "complete_sha256"), "same_latest_F_parent_required")
        initial = read(folder / "initialization.json")
        proof = initial.get("full_history_initialization", {})
        need(initial.get("id") == initial.get("run") == training["id"]
             and initial.get("lora_sha256") == protocol["common_parent"]["adapter_sha256"]
             and proof.get("parent_lora_exact") is True and proof.get("fresh_optimizer") is True
             and proof.get("loaded_lora_sha256") == protocol["common_parent"]["adapter_sha256"]
             and proof.get("parent_optimizer_reused") is False and proof.get("lora_parameters") == 6193152
             and proof.get("added_parameters") == 0,
             "actual_common_LoRA_and_fresh_optimizer_required")
        ids = training["ids"]
        need(len(ids) == len(set(ids)) == 4096 and ids == sorted(ids), "sorted_unique_4096_QA_required")
        complete_schedule = [[[ids[i] for i in sample_indices(4096, update, 4, 4, rank, 17)]
                              for rank in range(4)] for update in range(256)]
        schedule_sha = hashlib.sha256(json.dumps(complete_schedule).encode()).hexdigest()
        need(training.get("full_history_schedule_sha256") == initial.get("full_history_schedule_sha256") == schedule_sha
             and (shared_schedule is None or shared_schedule == schedule_sha), "full_256_update_schedule_differs")
        shared_schedule = schedule_sha
        state = torch.load(checkpoint / "training.pt", map_location="cpu", weights_only=True)
        need(state.get("run") == training["id"] == receipt["run"]
             and state.get("update") == receipt["update"] == args.target and len(state.get("rng", [])) == 4
             and all(set(value) == {"cpu", "cuda"} and all(isinstance(t, torch.Tensor) and t.dtype == torch.uint8
                         and t.numel() > 0 for t in value.values()) for value in state["rng"]),
             "serialized_checkpoint_and_four_rank_RNG_required")
        parameters = state["parameters"]
        groups = parameter_groups(parameters)
        need(set(parameters) == set(groups["lora"]) and not groups["temporal"] and not groups["calibration"]
             and sum(p.numel() for p in parameters.values()) == 6193152 and finite(parameters, torch)
             and tensor_digest(parameters) == receipt["adapter_sha256"], "exact_finite_LoRA_only_checkpoint_required")
        group_proof = {key: {"sha256": tensor_digest(value), "parameters": sum(p.numel() for p in value.values())}
                       for key, value in groups.items()}
        need(group_proof == receipt["parameter_groups"] and finite(state["optimizer"], torch)
             and len(state["optimizer"]["param_groups"]) == 1
             and state["optimizer"]["param_groups"][0]["weight_decay"] == 0,
             "checkpoint_groups_and_finite_single_optimizer_required")
        metrics = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines() if line.strip()]
        need(metrics == state["metrics"] and len(metrics) == args.target, "checkpoint_log_update_coverage_differs")
        for update, entry in enumerate(metrics):
            need(entry["update"] == update + 1 and entry["question_ids_by_rank"] == complete_schedule[update]
                 and entry.get("full_history_schedule_sha256") == schedule_sha
                 and entry["effective_batch_size"] == 16 and entry["teacher_questions"] == 0
                 and all(math.isfinite(entry[key]) and entry[key] > 0
                         for key in ("lora_gradient_norm_after_clip", "lora_parameter_update_l2")),
                 "actual_order_and_finite_positive_QA_updates_required")
        order = [entry["question_ids_by_rank"] for entry in metrics]
        need(actual_order is None or actual_order == order, "paired_actual_rank_orders_differ")
        actual_order = order
        for rank in range(4):
            parity = read(folder / f"native-parity-rank{rank}.json")
            need(parity.get("passed") is True
                 and parity.get("protocol") == "native-prefix-matched-parity-v1"
                 and parity.get("native_prefix") == "all" and parity.get("dtype") == "torch.bfloat16"
                 and parity.get("tolerance") == .05
                 and all(type(parity.get(key)) in (int, float) and math.isfinite(parity[key])
                         and 0 <= parity[key] <= .05 for key in (
                             "teacher_forced_max_all_vocab_logit_gap", "cached_max_all_vocab_logit_gap"))
                 and parity.get("added_parameters") == 0 and parity.get("side_readers") is False
                 and parity.get("carried_lm_state") is False and parity.get("observed_blocks", 0) >= 2,
                 "all_four_actual_rank_native_parities_required")
        status = read(folder / "status.json")
        need(status.get("update") == args.target and status.get("target_updates") == 256
             and status.get("completed") == (args.target == 256), "honest_schedule_completion_required")
        results[arm] = {"passed": True, "updates": args.target, "presentations": 16 * args.target,
                        "checkpoint_complete_sha256": sha(checkpoint / "complete.json"),
                        "parameter_sha256": receipt["adapter_sha256"], "four_rank_native_parity": True,
                        "serialized_parameters_and_optimizer_finite": True}
    value = {"complete": True, "passed": True, "target_update": args.target, "model_release_id": release["id"],
             "world_size": 4, "same_initial_LoRA": True, "same_complete_schedule": True,
             "same_actual_ID_order": True, "schedule_sha256": shared_schedule, "arms": results,
             "quality_read": False, "audit_source_sha256": sha(__file__),
             "rank_equality_scope": "Pinned checkpoint writer compares all four rank parameter digests; auditor verifies the published tensor copy and all four RNG states."}
    write(args.out, value)
    print(json.dumps({"complete": True, "passed": True, "target_update": args.target, "quality_read": False}))


if __name__ == "__main__":
    main()
