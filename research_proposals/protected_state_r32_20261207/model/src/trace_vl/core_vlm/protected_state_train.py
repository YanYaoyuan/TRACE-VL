"""Four-rank QA training of protected/capacity head gates plus LM LoRA."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import fcntl
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from trace_vl.v3.backbone import Backbone
from trace_vl.v3.config import BackboneConfig, StreamConfig
from trace_vl.v3.run_io import atomic_text, ensure_run_manifest

from .data import read_split
from .protected_state_native import make_protected_state_qa, validate_batch_native
from .protected_state_migration import initialize_r32_lora, parent_function_parity, expanded_capacity_statistics
from .native_recent import make_native_qa
from .protected_state_training import (PROTOCOL, PARENT, authenticate_release, digest,
    load_protocol, observation_binding, parameter_schema, parent_training, prepare_model_backend,
    require, resolved_config, sha, training_samples, training_video_hashes, validate_curriculum, verify_initialization)
from .protected_state_validation import validate_zero_native
from .train import (checked_checkpoint, collective_list, gradient_norm, latest_checkpoint,
                    parameter_delta_norm, restore_checkpoint, sample_indices, save_checkpoint, tensor_digest)


def cap_memory(device, gib):
    require(float(gib) == 39., "owner_requested_39GiB_allocator_cap_required")
    torch.cuda.set_device(device)
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(gib * 2**30 / total, device=device)


def main():
    import transformers
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--arm", choices=("protected", "capacity"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--memory-cap-gib", type=float, default=39.)
    args = parser.parse_args()
    os.umask(0o077)
    protocol, external_backend = load_protocol(args.protocol)
    config = resolved_config(protocol, args.arm)
    release = authenticate_release()
    world, rank, local = (int(os.environ.get(key, value)) for key, value in
                           (("WORLD_SIZE", 1), ("RANK", 0), ("LOCAL_RANK", 0)))
    require(world == 4 and (args.stop_after is None or 0 < args.stop_after <= config["updates"]),
            "protected_state_train_requires_four_ranks_and_bounded_stop_after")
    cap_memory(local, args.memory_cap_gib)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{local}"))
    torch.manual_seed(17)
    torch.cuda.manual_seed_all(17)
    backend = prepare_model_backend(external_backend)
    parent, _ = parent_training(config["model"])
    rows = sorted(read_split(Path(config["manifest"]), "train"), key=lambda row: row["id"])
    validate_curriculum(rows, world, protocol["training"])
    videos = training_video_hashes(rows, config["training_media_index"])
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = None
    if rank == 0:
        lock = (out / ".train.lock").open("a")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        schedule = [[[rows[index]["id"] for index in sample_indices(len(rows), update, world, 4, worker, 17)]
                     for worker in range(world)] for update in range(config["updates"])]
        scheduled = [qid for update in schedule for worker in update for qid in worker]
        require(len(scheduled) == len(set(scheduled)) == len(rows)
                and set(scheduled) == {row["id"] for row in rows},
                "scaled_schedule_must_visit_every_unique_TRAIN_question_once_without_padding")
        code_names = ("native.py", "data.py", "feature_cache.py", "t2_evaluate.py", "../v3/backbone.py",
                      "protected_state.py", "protected_state_torchops.py", "protected_state_native.py",
                      "protected_state_training.py", "protected_state_migration.py", "protected_state_cache.py", "protected_state_cache_budget.py", "protected_state_train.py", "protected_state_validation.py", "train.py")
        run = {"protocol": PROTOCOL, "config": config, "world_size": world,
            "objective": "mean per-question answer-token CE including EOS; gradients to matched gates and LM LoRA",
            "protected_state_arm": args.arm, "protected_state_release": release,
            "protected_state_schedule_sha256": digest(schedule), "manifest_sha256": sha(config["manifest"]),
            "ids": [row["id"] for row in rows], "videos": videos, "model": parent["model"],
            "data_receipt_sha256": protocol["training"]["data_complete_sha256"],
            "unique_TRAIN_questions": len(rows), "epochs": 1, "duplicate_padding": False,
            "torch": str(torch.__version__), "transformers": transformers.__version__,
            "initial_checkpoint": {"run": parent["id"], **PARENT}, "model_backend": backend,
            "backend_contract": external_backend, "backend_contract_sha256": sha(protocol["backend_contract"]),
            "protocol_sha256": sha(args.protocol), "deterministic_algorithms": True,
            "code": {name: sha(Path(__file__).parent / name) for name in code_names},
            "shared_gpu_policy": {"allocator_cap_GiB_per_rank": 39, "unowned_jobs_touched": False}}
        run["native_observation_binding"] = observation_binding(run)
        run["id"] = digest(run)
        ensure_run_manifest(out / "run.json", run)
    dist.barrier()
    run = json.loads((out / "run.json").read_text())
    require(run.get("protected_state_arm") == args.arm and run.get("protected_state_release") == release
            and run.get("id") == digest({key: value for key, value in run.items() if key != "id"}),
            "protected_state_published_run_identity_changed")
    previous = latest_checkpoint(out, run["id"])
    if previous is not None and checked_checkpoint(previous, run["id"])["update"] == config["updates"]:
        dist.destroy_process_group()
        return
    bb = Backbone(BackboneConfig(name=config["model"], dtype="bfloat16", local_files_only=True),
                  StreamConfig(pixels_per_frame=65536), device=f"cuda:{local}")
    bb.add_lora(8, 16, dropout=0., adapter=str(Path(config["init_checkpoint"]) / "adapter"))
    samples = training_samples(bb, config, rows, run)
    first_indices = sample_indices(len(rows), 0, world, 4, rank, 17)
    initial_batch = samples.batch([rows[index] for index in first_indices])
    first_steps, first_record = initial_batch[0]
    plain = make_native_qa(bb, native_prefix="all", mode="grid", pool_grid=(4, 4),
                           recent_dense_steps=2, answer_end_token_id=bb.tokenizer.eos_token_id)
    plain.eval()
    with torch.no_grad():
        old_logits, old_targets, _ = plain.answer_logits(first_steps, first_record)
    plain.close()
    del plain
    initialize_r32_lora(bb, config["init_checkpoint"])
    bb.enable_checkpointing()
    net = make_protected_state_qa(bb, args.arm, backend, answer_end_token_id=bb.tokenizer.eos_token_id)
    migration_parity = parent_function_parity(net, first_steps, first_record, old_logits, old_targets)
    atomic_text(out / f"migration-parity-rank{rank}.json", json.dumps(migration_parity, indent=2) + "\n")
    del old_logits, old_targets, initial_batch
    params, groups = parameter_schema(net)
    initial = verify_initialization(net, parent)
    require(bool(getattr(bb.model, "is_gradient_checkpointing", False)),
            "protected_state_nonreentrant_checkpointing_required")
    if rank == 0:
        initial.update(run=run["id"], native_path=net.architecture_config(),
            protected_state_schedule_sha256=run["protected_state_schedule_sha256"],
            parameter_groups={name: {"sha256": tensor_digest(values), "parameters": sum(p.numel() for p in values.values())}
                              for name, values in groups.items()})
        ensure_run_manifest(out / "initialization.json", {"id": run["id"], **initial})
    optimizer = torch.optim.AdamW([
        {"params": list(groups["lora"].values()), "lr_multiplier": 1.},
        {"params": list(groups["protected_state"].values()), "lr_multiplier": 10.}], lr=2e-5, weight_decay=0.)
    require(not optimizer.state, "protected_state_fresh_optimizer_required")
    torch.manual_seed(100017)
    torch.cuda.manual_seed_all(100017)
    start, metrics = (0, []) if previous is None else restore_checkpoint(previous, run["id"], params, optimizer, rank, world)
    wrapped = DDP(net, device_ids=[local], broadcast_buffers=False)
    if rank == 0:
        atomic_text(out / "metrics.jsonl", "".join(json.dumps(value) + "\n" for value in metrics))
    began = time.monotonic()
    end = args.stop_after or config["updates"]
    try:
        for update in range(start, end):
            tick = time.monotonic()
            net.train()
            optimizer.zero_grad(set_to_none=True)
            lr = 2e-5 * (.1 + .9 * .5 * (1 + math.cos(math.pi * update / (config["updates"] - 1))))
            for group in optimizer.param_groups:
                group["lr"] = lr * group["lr_multiplier"]
            indices = sample_indices(len(rows), update, world, 4, rank, 17)
            prep = time.monotonic()
            batch = samples.batch([rows[index] for index in indices])
            prep_seconds = time.monotonic() - prep
            loss_sum, tokens, visual = 0., 0, 0
            size = config["microbatch_size"]
            require(len(batch) == 4 and 4 // size == config["accumulation"], "real_batch_global16_layout_required")
            for micro, offset in enumerate(range(0, len(batch), size)):
                chunk = batch[offset:offset + size]
                visuals, records = [item[0] for item in chunk], [item[1] for item in chunk]
                bb.language_model.train()
                if update == 0 and micro == 0:
                    parity = validate_zero_native(net, visuals[0], records[0])
                    atomic_text(out / f"native-parity-rank{rank}.json", json.dumps(parity, indent=2) + "\n")
                    batch_parity = validate_batch_native(net, visuals, records)
                    atomic_text(out / f"batch-parity-rank{rank}.json", json.dumps(batch_parity, indent=2) + "\n")
                context = wrapped.no_sync() if micro < config["accumulation"] - 1 else nullcontext()
                offload = torch.autograd.graph.save_on_cpu(pin_memory=True) if config["activation_cpu_offload"] else nullcontext()
                with context, offload:
                    loss, meta = wrapped(visuals, records)
                    require(bool(torch.isfinite(loss)), "protected_state_nonfinite_QA_loss")
                    (loss / config["accumulation"]).backward()
                loss_sum += float(loss.detach()) * len(chunk)
                tokens += meta["answer_tokens"]
                visual += meta["visual_tokens_total"]
            require(all(value.grad is not None and bool(torch.isfinite(value.grad).all()) for value in params.values()),
                    "protected_state_all_LoRA_and_gate_gradients_must_exist_and_be_finite")
            norm = float(torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True))
            lora_norm, gate_norm = gradient_norm(groups["lora"]), gradient_norm(groups["protected_state"])
            require(math.isfinite(lora_norm) and lora_norm > 0 and math.isfinite(gate_norm) and gate_norm > 0,
                    "both_LoRA_and_new_gates_must_receive_QA_gradients")
            expanded = expanded_capacity_statistics(groups["lora"])
            before = {name: value.detach().clone() for name, value in params.items()}
            optimizer.step()
            deltas = {name: parameter_delta_norm(groups[name], before) for name in ("lora", "protected_state")}
            expanded.update(expanded_capacity_statistics(groups["lora"], before))
            del before
            require(all(math.isfinite(value) and value > 0 for value in expanded.values()),
                    "new_rank_directions_and_MLP_must_receive_gradients_and_actual_updates")
            require(all(math.isfinite(value) and value > 0 for value in deltas.values()),
                    "both_LoRA_and_new_gates_must_actually_update")
            totals = torch.tensor([loss_sum, tokens, visual], dtype=torch.float64, device=bb.device)
            dist.all_reduce(totals)
            peaks = torch.tensor([torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
                                 dtype=torch.float64, device=bb.device)
            dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
            entry = {**expanded, "update": update + 1, "loss": float(totals[0]) / 16,
                "answer_tokens": int(totals[1]), "visual_tokens": int(totals[2]),
                "question_ids_by_rank": collective_list([record["id"] for _steps, record in batch], world),
                "lr": lr, "gate_lr": lr * 10, "protected_state_arm": args.arm,
                "protected_state_schedule_sha256": run["protected_state_schedule_sha256"],
                "gradient_norm": norm, "lora_gradient_norm_after_clip": lora_norm,
                "protected_state_gradient_norm_after_clip": gate_norm,
                "lora_parameter_update_l2": deltas["lora"], "protected_state_parameter_update_l2": deltas["protected_state"],
                "effective_batch_size": 16, "microbatch_size": config["microbatch_size"],
                "accumulation": config["accumulation"], "real_batched_native_forward": True,
                "seconds_per_update": time.monotonic() - tick,
                "sample_preparation_seconds_rank0": prep_seconds,
                "wall_seconds_this_invocation": time.monotonic() - began,
                "vision_cache_hits_rank0": samples.hits, "vision_cache_writes_rank0": samples.persisted_writes,
                "vision_cache_legacy_hits_rank0": samples.legacy_hits,
                "vision_cache_skipped_writes_rank0": samples.skipped_writes,
                "vision_cache_evicted_files_rank0": samples.budget.evicted_files,
                "vision_cache_evicted_bytes_rank0": samples.budget.evicted_bytes,
                "vision_cache_bytes_last_publication_rank0": samples.budget.cached_bytes,
                "vision_cache_session_counts_by_rank": collective_list(
                    {"hits": samples.hits, "writes": samples.persisted_writes, "legacy_hits": samples.legacy_hits,
                     "skipped_writes": samples.skipped_writes, "evicted_files": samples.budget.evicted_files,
                     "evicted_bytes": samples.budget.evicted_bytes}, world),
                "peak_allocated_gib_max": float(peaks[0]) / 2**30,
                "peak_reserved_gib_max": float(peaks[1]) / 2**30}
            metrics.append(entry)
            if rank == 0:
                with (out / "metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(entry) + "\n")
                print(json.dumps(entry), flush=True)
            if (update + 1) % config["save_every"] == 0 or update + 1 == end:
                save_checkpoint(out, update + 1, run["id"], bb, params, optimizer, rank, world, metrics)
        if args.stop_after == 2:
            trained_batch_parity = validate_batch_native(net, visuals, records)
            atomic_text(out / f"trained-batch-parity-rank{rank}.json",
                        json.dumps(trained_batch_parity, indent=2) + "\n")
        final = latest_checkpoint(out, run["id"])
        record = checked_checkpoint(final, run["id"])
        if rank == 0:
            atomic_text(out / "status.json", json.dumps({"completed": record["update"] == config["updates"],
                "run": run["id"], "update": record["update"], "target_updates": config["updates"],
                "checkpoint": final.name, "world_size": 4, "protected_state_arm": args.arm,
                "trainable_parameters": sum(p.numel() for p in params.values()),
                "adapter_sha256": record["adapter_sha256"]}, indent=2) + "\n")
    finally:
        net.close()
        dist.destroy_process_group()
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    main()
