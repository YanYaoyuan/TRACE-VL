"""Two actual TRAIN QA updates per new arm under shared-GPU resource limits."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import json
import math
import os
from pathlib import Path
import time

import torch

from trace_vl.v3.backbone import Backbone
from trace_vl.v3.config import BackboneConfig, StreamConfig

from .data import read_split
from .protected_state_native import make_protected_state_qa
from .protected_state_train import cap_memory
from .protected_state_migration import initialize_r32_lora
from .protected_state_training import (authenticate_release, digest, load_protocol,
    parameter_schema, parent_training, prepare_model_backend, require, resolved_config,
    sha, training_samples, verify_initialization)
from .protected_state_validation import validate_cached_internal, validate_zero_native
from .train import (checked_checkpoint, gradient_norm, parameter_delta_norm,
                    restore_checkpoint, save_checkpoint, tensor_digest)

FIXTURE = Path("/data/yyy/tracevl-runs/f-input-budget-20261202-002/TRAIN-fixture/train.jsonl")


def tree_signature(value):
    if isinstance(value, torch.Tensor):
        return {"sha256": tensor_digest({"value": value.reshape(-1)}),
                "shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return [[str(type(key)), str(key), tree_signature(item)]
                for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))]
    if isinstance(value, (tuple, list)):
        return [tree_signature(item) for item in value]
    require(value is None or isinstance(value, (int, float, str, bool)), "unsupported_probe_optimizer_tree")
    return value


def run_arm(arm, args, protocol, external, release, parent, row):
    torch.manual_seed(17)
    torch.cuda.manual_seed_all(17)
    config = resolved_config(protocol, arm)
    # This separately declared engineering fixture remains original TRAIN, not dev.
    config["training_media_index"] = parent["config"]["training_media_index"]
    backend = prepare_model_backend(external)
    bb = Backbone(BackboneConfig(name=config["model"], dtype="bfloat16", local_files_only=True),
                  StreamConfig(pixels_per_frame=65536), device="cuda:0")
    bb.add_lora(8, 16, dropout=0., adapter=str(Path(config["init_checkpoint"]) / "adapter"))
    initialize_r32_lora(bb, config["init_checkpoint"])
    bb.enable_checkpointing()
    net = make_protected_state_qa(bb, arm, backend, answer_end_token_id=bb.tokenizer.eos_token_id)
    try:
        params, groups = parameter_schema(net)
        initial = verify_initialization(net, parent)
        require(bool(getattr(bb.model, "is_gradient_checkpointing", False)), "probe_nonreentrant_checkpointing_required")
        # Use the parent's complete manifest/ID/video identity, so even this
        # one-row TRAIN admission reads the already-built dense cache entry.
        cache_run = {**parent, "protected_state_release": release}
        from .protected_state_training import observation_binding
        cache_run["native_observation_binding"] = observation_binding(cache_run)
        samples = training_samples(bb, config, [row], cache_run)
        steps, record = samples.batch([row])[0]
        require(len(steps) == 64 and len(set(record["native_layout"].audit["frame_indices"])) == 128
                and samples.hits == 1 and samples.writes == 0,
                "actual128frame_TRAIN_fixture_must_reuse_existing_dense_features")
        native = validate_zero_native(net, steps, record)
        optimizer = torch.optim.AdamW([
            {"params": list(groups["lora"].values()), "lr_multiplier": 1.},
            {"params": list(groups["protected_state"].values()), "lr_multiplier": 10.}], lr=2e-5, weight_decay=0.)
        require(not optimizer.state, "probe_optimizer_must_be_fresh")
        updates = []
        torch.cuda.reset_peak_memory_stats()
        for update in range(2):
            net.train()
            optimizer.zero_grad(set_to_none=True)
            lr = 2e-5 * (.1 + .9 * .5 * (1 + math.cos(math.pi * update / (config["updates"] - 1))))
            for group in optimizer.param_groups:
                group["lr"] = lr * group["lr_multiplier"]
            before = {name: value.detach().clone() for name, value in params.items()}
            offload = torch.autograd.graph.save_on_cpu(pin_memory=True) if config["activation_cpu_offload"] else nullcontext()
            with offload:
                loss, _ = net(steps, record)
                require(bool(torch.isfinite(loss)), "probe_nonfinite_QA_loss")
                loss.backward()
            require(all(value.grad is not None and bool(torch.isfinite(value.grad).all()) for value in params.values()),
                    "probe_all_LoRA_and_gate_gradients_must_exist_and_be_finite")
            lora_norm, gate_norm = gradient_norm(groups["lora"]), gradient_norm(groups["protected_state"])
            torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
            optimizer.step()
            lora_delta = parameter_delta_norm(groups["lora"], before)
            gate_delta = parameter_delta_norm(groups["protected_state"], before)
            require(all(math.isfinite(value) and value > 0 for value in (lora_norm, gate_norm, lora_delta, gate_delta)),
                    "probe_both_new_gates_and_LoRA_require_actual_QA_gradient_and_movement")
            updates.append({"update": update + 1, "all_gradients_finite": True,
                "lora_gradient_norm": lora_norm, "protected_state_gradient_norm": gate_norm,
                "lora_delta_norm": lora_delta, "protected_state_delta_norm": gate_delta})
            del before, loss
        internal = validate_cached_internal(net, steps, record)
        net.eval()
        with torch.no_grad():
            teacher, targets, _ = net.answer_logits(steps, record)
            generation, first = net.generate_native(steps, record, max_new_tokens=8,
                eos_ids=bb.tokenizer.eos_token_id, return_first_logits=True)
        expected_optimizer = digest(tree_signature(optimizer.state_dict()))
        run_id = digest({"protocol": "protected-state-two-QA-engineering-v1", "release_id": release["id"],
                         "arm": arm, "parent": parent["id"], "fixture_sha256": sha(args.fixture)})
        folder = args.out / "private" / arm
        folder.mkdir(parents=True)
        save_checkpoint(folder, 2, run_id, bb, params, optimizer, 0, 1, [])
        checkpoint = folder / "checkpoint-000002"
        saved = torch.load(checkpoint / "training.pt", map_location="cpu", weights_only=True)
        with torch.no_grad():
            next(iter(groups["lora"].values())).add_(1.)
            next(iter(groups["protected_state"].values())).add_(1.)
        optimizer.state.clear()
        torch.rand(1)
        torch.rand(1, device="cuda:0")
        restored, _ = restore_checkpoint(checkpoint, run_id, params, optimizer, 0, 1)
        require(restored == 2 and tensor_digest(params) == checked_checkpoint(checkpoint, run_id)["adapter_sha256"]
                and digest(tree_signature(optimizer.state_dict())) == expected_optimizer
                and torch.equal(torch.get_rng_state(), saved["rng"][0]["cpu"])
                and torch.equal(torch.cuda.get_rng_state(), saved["rng"][0]["cuda"]),
                "probe_exact_parameters_optimizer_RNG_roundtrip_required")
        with torch.no_grad():
            teacher_after, targets_after, _ = net.answer_logits(steps, record)
            generation_after, first_after = net.generate_native(steps, record, max_new_tokens=8,
                eos_ids=bb.tokenizer.eos_token_id, return_first_logits=True)
        require(torch.equal(teacher, teacher_after) and torch.equal(targets, targets_after)
                and generation == generation_after and torch.equal(first, first_after),
                "probe_checkpoint_teacher_EOS_raw8_all_vocab_roundtrip_differs")
        return {"passed": True, "actual_updates": 2, "native_zero_exact": True,
            "native_zero_proof": native, "internal_cached_parity": internal,
            "initialization": initial, "actual_TRAIN_frames": 128, "updates": updates,
            "operator": net.architecture_config(), "backend": backend,
            "roundtrip": {"parameters_exact": True, "optimizer_exact": True, "RNG_exact": True,
                "teacher_all_vocab_exact": True, "targets_EOS_exact": True, "raw8_first_all_vocab_exact": True},
            "existing_dense_cache_hits": samples.hits, "existing_dense_cache_writes": samples.writes,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    finally:
        net.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--memory-cap-gib", type=float, default=39.)
    args = parser.parse_args()
    os.umask(0o077)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and int(os.environ.get("WORLD_SIZE", "1")) == 1
            and not args.out.exists(), "fresh_single_GPU0_shared_TRAIN_probe_required")
    cap_memory(0, args.memory_cap_gib)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    protocol, external = load_protocol(args.protocol)
    release = authenticate_release()
    parent, _ = parent_training(protocol["model"])
    original = {row["id"]: row for row in read_split(Path(parent["config"]["manifest"]), "train")}
    rows = read_split(args.fixture, "train")
    require(len(rows) == 1 and rows[0] == original.get(rows[0]["id"]),
            "probe_must_use_unmodified_authenticated_parent_TRAIN_engineering_row")
    args.out.mkdir(parents=True)
    began, results = time.monotonic(), {}
    for arm in ("capacity", "protected"):
        results[arm] = run_arm(arm, args, protocol, external, release, parent, rows[0])
        gc.collect()
        torch.cuda.empty_cache()
    result = {"complete": True, "passed": True, "engineering_only": True,
        "protocol": "protected-state-two-QA-engineering-v1", "release_id": release["id"],
        "actual_updates_per_arm": 2, "arms": results, "benchmark_questions_read": 0,
        "quality_result": False, "backend_contract_sha256": sha(protocol["backend_contract"]),
        "allocator_cap_GiB": 39, "unowned_jobs_touched": False,
        "activation_cpu_offload": protocol["training"]["activation_cpu_offload"],
        "seconds": time.monotonic() - began}
    (args.out / "receipt.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"complete": True, "passed": True, "receipt_sha256": sha(args.out / "receipt.json")}))


if __name__ == "__main__":
    main()
