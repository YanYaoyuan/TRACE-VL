#!/usr/bin/env python3
"""Four-rank inference-cache-aware QA training with restricted visual-history FA.

New training policy over an unchanged, authenticated frozen source release.
B1 x accumulation4 x four ranks; no HF gradient checkpointing. Native GDN cache
updates are functional across the complete forward/backward graph. Full adapter,
optimizer, RNG and metrics checkpoints use the original audited atomic format.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import fcntl
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
from types import MethodType

PROTOCOL = "trace-history-channel-joint-QA-v1"


def need(value, code):
    if not value:
        raise ValueError(code)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def configuration(protocol, arm):
    t = protocol["training"]
    need(protocol["protocol"] == PROTOCOL and protocol["schema"] == "trace-history-channel-training-v1"
         and protocol["arms"] == ["capacity", "protected"] and protocol["world_size"] == 4
         and protocol["attention_policy"] == "drop_old_visual" and protocol["recent_steps"] == 2,
         "new_explicit_restricted_history_training_policy_required")
    fixed = {"updates": 1024, "global_batch": 16, "microbatch_size": 1, "accumulation": 4,
             "seed": 17, "lr": 2e-5, "gate_lr": 2e-4, "memory_cap_gib": 39,
             "gradient_checkpointing": False, "activation_cpu_offload": False,
             "lora_rank": 32, "lora_alpha": 64, "fresh_optimizer": True,
             "legacy_feature_cache_reuse": False, "save_every": 64,
             "steps": 64, "pixels": 65536, "mode": "grid", "pool_grid": [4, 4],
             "recent_dense_steps": 2, "native_prefix": "all", "timestamp_policy": "native-index-fps"}
    need(all(t.get(k) == v for k, v in fixed.items()), "fixed_B1_acc4_noCKPT_native_history_recipe_required")
    return {**t, "model": protocol["model"], "arm": arm,
        "training_media_index": t["media_index"], "rank": 32, "alpha": 64,
        "native_observation_policy": t["observation_policy"], "native_check": False,
        "decode_workers": 4, "selected_layer_indices": [24, 25, 26],
        "history_attention_policy": "drop_old_visual", "cached_QA_training": True,
        "functional_native_GDN_cache_updates": True}



def _history_forward(core, torch):
    def forward(self, steps, record):
        logits, targets, meta = core.history_answer_logits(self, steps, record,
            "drop_old_visual", recent_steps=2)
        return torch.nn.functional.cross_entropy(logits[0].float(), targets), meta
    return forward



def _bind_history_policy(net, core, torch):
    """Make the trained default generation path explicit and safe to reuse.

    Counterfactual full-FA evaluation must call the external core with policy
    "full" explicitly; default generation on this newly trained model is pruned.
    """
    net.forward = MethodType(_history_forward(core, torch), net)
    def generate(self, steps, record, *, max_new_tokens=8, eos_ids=None, return_first_logits=False):
        return core.generate_history_answer(self, steps, record, "drop_old_visual",
            recent_steps=2, max_new_tokens=max_new_tokens, eos_ids=eos_ids,
            return_first_logits=return_first_logits)
    net.generate_native = MethodType(generate, net)
    original_architecture = net.architecture_config
    def architecture(self):
        return {**original_architecture(), "trained_history_FA_policy": "drop_old_visual",
            "default_generation_history_FA_policy": "drop_old_visual",
            "pruned_before_any_question_token": True, "historical_text_KV_retained": True,
            "cached_QA_training": True, "constant_memory_streaming_claim": False,
            "E_only_history_channel_claim": False}
    net.architecture_config = MethodType(architecture, net)


def _frozen_model_context(config):
    """Authenticate the original model source and the separate new policy."""
    path = Path(config)
    protocol = read(path)
    stage = Path(protocol["original_stage"]).resolve()
    binding = read(stage / "stage-binding.json")
    need(binding["git_commit"] == protocol["original_training_source_commit"]
         and binding["bundle_sha256"] == protocol["original_stage_bundle_sha256"]
         and Path(protocol["source_root"]).resolve() == stage / "model",
         "new_loader_original_source_stage_binding_required")
    auth = module_at("trace_history_shared_loader_source_auth", stage / "evaluation/evaluate_official.py")
    auth.verify_package(stage, protocol["original_stage_bundle_sha256"])
    need(sha(protocol["backend_contract"]) == protocol["backend_contract_sha256"], "new_loader_backend_pin_changed")
    frozen = auth.frozen_modules(read(stage / "orchestration/protocol.json"))
    frozen["common"].preimport_environment()
    sys.path.insert(0, str(stage / "model/src"))
    helper = importlib.import_module("trace_vl.core_vlm.protected_state_training")
    release = helper.authenticate_release()
    core_path = Path(__file__).resolve().parents[1] / protocol["history_core"]["path"]
    need(sha(core_path) == protocol["history_core"]["sha256"], "new_loader_history_core_pin_changed")
    return path, protocol, helper, release, core_path


def build_history_model(config, arm, device="cuda:0", *, adapter_checkpoint=None):
    """Construct a new-policy model using the unchanged original source.

    With no adapter checkpoint this constructs the original grid256 rank8 to
    rank32+MLP initialization and fresh zero gates. For inference, the separately
    authenticated checkpoint loader below supplies its rank32 adapter directory.
    Returns (backbone, net, construction_proof). This function never starts DDP,
    optimization, sampling or evaluation.
    """
    path, protocol, helper, release, core_path = _frozen_model_context(config)
    cfg = configuration(protocol, arm)
    torch = importlib.import_module("torch")
    bbmod = importlib.import_module("trace_vl.v3.backbone")
    bbconfig = importlib.import_module("trace_vl.v3.config")
    migration = importlib.import_module("trace_vl.core_vlm.protected_state_migration")
    native = importlib.import_module("trace_vl.core_vlm.protected_state_native")
    device = torch.device(device)
    torch.cuda.set_device(device)
    backend = helper.prepare_model_backend(read(protocol["backend_contract"]))
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(39 * (1 << 30) / total, device)
    bb = bbmod.Backbone(bbconfig.BackboneConfig(name=cfg["model"], dtype="bfloat16", local_files_only=True),
        bbconfig.StreamConfig(pixels_per_frame=65536), device=str(device))
    if adapter_checkpoint is None:
        helper.parent_training(cfg["model"])
        bb.add_lora(8, 16, dropout=0., adapter=str(Path(cfg["init_checkpoint"]) / "adapter"))
        migration.initialize_r32_lora(bb, cfg["init_checkpoint"])
    else:
        bb.add_lora(32, 64, dropout=0., adapter=str(Path(adapter_checkpoint) / "adapter"))
        migration.install_rank_preserving_forwards(bb)
    if hasattr(bb.model, "gradient_checkpointing_disable"):
        bb.model.gradient_checkpointing_disable()
    net = native.make_protected_state_qa(bb, arm, backend, answer_end_token_id=bb.tokenizer.eos_token_id)
    core = module_at("trace_history_shared_loader_external_core", core_path)
    _bind_history_policy(net, core, torch)
    return bb, net, {"protocol_sha256": sha(path), "original_release": release,
        "history_core_sha256": sha(core_path), "cached_QA_training": True,
        "gradient_checkpointing": False, "original_compatibility_arithmetic_retained": True,
        "trained_history_FA_policy": "drop_old_visual", "default_generation_history_FA_policy": "drop_old_visual",
        "historical_text_KV_retained": True, "constant_memory_streaming_claim": False}


def load_history_model(config, checkpoint, device="cuda:0"):
    """Strict new-run loader; does not weaken the frozen old-run loader.

    config must be the immutable new training JSON path. Returns the original
    loader's five-item convention: (backbone, net, run, receipt, loaded_proof).
    """
    path, protocol, helper, release, core_path = _frozen_model_context(config)
    checkpoint = Path(checkpoint)
    run = read(checkpoint.parent / "run.json")
    arm = run.get("protected_state_arm")
    cfg = configuration(protocol, arm)
    need(arm in ("capacity", "protected") and run.get("protocol") == PROTOCOL
         and run.get("config") == cfg and run.get("protocol_sha256") == sha(path)
         and run.get("trainer_sha256") == sha(__file__)
         and run.get("external_history_core_sha256") == sha(core_path)
         and run.get("protected_state_release") == release
         and run.get("id") == digest({k: v for k, v in run.items() if k != "id"}),
         "new_history_checkpoint_run_config_source_identity_required")
    helper.validate_data_receipt(protocol["training"])
    training = importlib.import_module("trace_vl.core_vlm.train")
    receipt = training.checked_checkpoint(checkpoint, run["id"])
    need(type(receipt.get("update")) is int and 0 < receipt["update"] <= 1024,
         "bounded_new_history_checkpoint_update_required")
    bb, net, construction = build_history_model(config, arm, device, adapter_checkpoint=checkpoint)
    try:
        loaded = helper.load_checkpoint_parameters(net, checkpoint, receipt)
        net.eval()
        net.requires_grad_(False)
        return bb, net, run, receipt, {**loaded, **construction}
    except BaseException:
        net.close()
        raise


def retire_owned_checkpoints(out, run_id, successor, training, protocol_sha256):
    """After full successor verification, retain CP2, milestones and latest.

    Caller rank0 owns .train.lock. The journal contains hashes and the verified
    successor before any owned obsolete directory is removed. No other run or
    cache directory is visited.
    """
    import shutil
    out = Path(out).resolve()
    successor = Path(successor)
    latest = training.checked_checkpoint(successor, run_id)
    keep = {2, 256, 512, 768, 1024, latest["update"]}
    for folder in sorted(out.glob("checkpoint-[0-9][0-9][0-9][0-9][0-9][0-9]")):
        need(folder.parent.resolve() == out and not folder.is_symlink(), "owned_checkpoint_direct_child_required")
        value = training.checked_checkpoint(folder, run_id)
        update = value["update"]
        if update in keep or update >= latest["update"]:
            continue
        journal = out / "checkpoint-retirement" / (folder.name + "-after-" + successor.name + ".json")
        receipt = {"run": run_id, "protocol_sha256": protocol_sha256,
            "owned_checkpoint": str(folder), "owned_complete_sha256": sha(folder / "complete.json"),
            "owned_files": value["files"], "verified_successor": str(successor),
            "verified_successor_complete_sha256": sha(successor / "complete.json"),
            "verified_successor_update": latest["update"], "retained_updates": sorted(keep),
            "retired_path": str(out / "checkpoint-retirement" / (".retired-" + folder.name + "-after-" + successor.name)),
            "scope": "owned obsolete nonmilestone checkpoint only; original runs and caches untouched"}
        journal.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        if journal.exists():
            need(journal.read_text() == raw, "owned_checkpoint_retirement_receipt_changed")
        else:
            with journal.open("x") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        # Remove the checkpoint from the committed-checkpoint glob atomically.
        # A crash during unlinking then leaves only an explicitly journaled,
        # hidden owned directory, never a half-deleted resumable checkpoint.
        retired = Path(receipt["retired_path"])
        need(not retired.exists(), "owned_retirement_destination_already_exists")
        folder.rename(retired)
        shutil.rmtree(retired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=("capacity", "protected"), required=True)
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    os.umask(0o077)
    sys.dont_write_bytecode = True
    protocol = read(args.config)
    config = configuration(protocol, args.arm)
    need(args.stop_after is None or 0 < args.stop_after <= 1024, "bounded_training_endpoint_required")
    world, rank, local = (int(os.environ.get(k, d)) for k, d in
        (("WORLD_SIZE", 1), ("RANK", 0), ("LOCAL_RANK", 0)))
    need(world == 4, "four_rank_global16_training_required")
    stage = Path(protocol["original_stage"]).resolve()
    binding = read(stage / "stage-binding.json")
    need(binding["git_commit"] == protocol["original_training_source_commit"]
         and binding["bundle_sha256"] == protocol["original_stage_bundle_sha256"]
         and Path(protocol["source_root"]).resolve() == stage / "model",
         "original_frozen_source_stage_binding_required")
    evaluator = module_at("trace_history_training_frozen_auth", stage / "evaluation/evaluate_official.py")
    evaluator.verify_package(stage, protocol["original_stage_bundle_sha256"])
    need(sha(protocol["backend_contract"]) == protocol["backend_contract_sha256"], "frozen_backend_contract_changed")
    core_path = Path(__file__).resolve().parents[1] / protocol["history_core"]["path"]
    need(sha(core_path) == protocol["history_core"]["sha256"], "new_history_core_bytes_changed")
    sys.path.insert(0, str(stage / "model/src"))
    frozen = evaluator.frozen_modules(read(stage / "orchestration/protocol.json"))
    frozen["common"].preimport_environment()
    torch = importlib.import_module("torch")
    dist = importlib.import_module("torch.distributed")
    DDP = importlib.import_module("torch.nn.parallel").DistributedDataParallel
    helper = importlib.import_module("trace_vl.core_vlm.protected_state_training")
    training = importlib.import_module("trace_vl.core_vlm.train")
    native = importlib.import_module("trace_vl.core_vlm.protected_state_native")
    migration = importlib.import_module("trace_vl.core_vlm.protected_state_migration")
    native_recent = importlib.import_module("trace_vl.core_vlm.native_recent")
    data = importlib.import_module("trace_vl.core_vlm.data")
    backbone_module = importlib.import_module("trace_vl.v3.backbone")
    backbone_config = importlib.import_module("trace_vl.v3.config")
    run_io = importlib.import_module("trace_vl.v3.run_io")
    transformers = importlib.import_module("transformers")
    release = helper.authenticate_release()
    helper.validate_data_receipt(protocol["training"])
    device = torch.device(f"cuda:{local}")
    torch.cuda.set_device(device)
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(39 * (1 << 30) / total, device)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("nccl", device_id=device)
    torch.manual_seed(17)
    torch.cuda.manual_seed_all(17)
    backend_contract = read(protocol["backend_contract"])
    backend = helper.prepare_model_backend(backend_contract)
    parent, _ = helper.parent_training(config["model"])
    need(config["init_checkpoint"] == helper.PARENT_CHECKPOINT
         and config["parent_complete_sha256"] == helper.PARENT_COMPLETE_SHA
         and config["parent_parameter_sha256"] == helper.PARENT_PARAMETER_SHA,
         "exact_original_grid256_parent_required")
    rows = sorted(data.read_split(Path(config["manifest"]), "train"), key=lambda r: r["id"])
    helper.validate_curriculum(rows, world, protocol["training"])
    videos = helper.training_video_hashes(rows, config["training_media_index"])
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = None
    if rank == 0:
        lock = (out / ".train.lock").open("a")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        schedule = [[[rows[i]["id"] for i in training.sample_indices(len(rows), u, world, 4, worker, 17)]
                     for worker in range(world)] for u in range(1024)]
        scheduled = [qid for update in schedule for worker in update for qid in worker]
        need(len(scheduled) == len(set(scheduled)) == len(rows) and set(scheduled) == {r["id"] for r in rows},
             "one_pass_unique_TRAIN_schedule_without_padding_required")
        names = ("native.py", "data.py", "feature_cache.py", "t2_evaluate.py", "../v3/backbone.py",
                 "protected_state.py", "protected_state_torchops.py", "protected_state_native.py",
                 "protected_state_training.py", "protected_state_migration.py", "protected_state_cache.py",
                 "protected_state_cache_budget.py", "train.py")
        source_dir = Path(helper.__file__).parent
        run = {"protocol": PROTOCOL, "config": config, "world_size": 4,
            "objective": "mean per-question gold answer+EOS CE with old visual FullAttention KV physically evicted before QA",
            "protected_state_arm": args.arm, "protected_state_release": release,
            "protected_state_schedule_sha256": digest(schedule), "manifest_sha256": sha(config["manifest"]),
            "ids": [r["id"] for r in rows], "videos": videos, "model": parent["model"],
            "data_receipt_sha256": protocol["training"]["data_complete_sha256"],
            "unique_TRAIN_questions": len(rows), "epochs": 1, "duplicate_padding": False,
            "torch": str(torch.__version__), "transformers": transformers.__version__,
            "initial_checkpoint": {"run": parent["id"], **helper.PARENT},
            "model_backend": backend, "backend_contract": backend_contract,
            "backend_contract_sha256": sha(protocol["backend_contract"]),
            "protocol_sha256": sha(args.config), "trainer_sha256": sha(__file__),
            "external_history_core_sha256": sha(core_path),
            "original_stage_bundle_sha256": protocol["original_stage_bundle_sha256"],
            "deterministic_algorithms": True,
            "code": {name: sha(source_dir / name) for name in names},
            "cached_QA_training": True, "functional_native_GDN_cache_updates": True,
            "gradient_checkpointing": False, "history_attention_policy": "drop_old_visual",
            "split_after_final_vision_end_before_any_question": True,
            "original_MRoPE_retained": True, "constant_memory_streaming_claim": False,
            "historical_text_KV_retained": True, "E_only_history_channel_claim": False,
            "shared_gpu_policy": {"allocator_cap_GiB_per_rank": 39, "unowned_jobs_touched": False}}
        run["native_observation_binding"] = helper.observation_binding(run)
        run["id"] = digest(run)
        run_io.ensure_run_manifest(out / "run.json", run)
    dist.barrier()
    run = read(out / "run.json")
    need(run["protocol"] == PROTOCOL and run["protected_state_arm"] == args.arm
         and run["protocol_sha256"] == sha(args.config) and run["trainer_sha256"] == sha(__file__)
         and run["protected_state_release"] == release
         and run["id"] == digest({k: v for k, v in run.items() if k != "id"}), "new_training_run_binding_changed")
    previous = training.latest_checkpoint(out, run["id"])
    end = args.stop_after or 1024
    if previous is not None and training.checked_checkpoint(previous, run["id"])["update"] >= end:
        dist.destroy_process_group()
        return
    bb = backbone_module.Backbone(backbone_config.BackboneConfig(name=config["model"], dtype="bfloat16", local_files_only=True),
        backbone_config.StreamConfig(pixels_per_frame=65536), device=str(device))
    bb.add_lora(8, 16, dropout=0., adapter=str(Path(config["init_checkpoint"]) / "adapter"))
    samples = helper.training_samples(bb, config, rows, run)
    first_indices = training.sample_indices(len(rows), 0, world, 4, rank, 17)
    first_steps, first_record = samples.batch([rows[first_indices[0]]])[0]
    plain = native_recent.make_native_qa(bb, native_prefix="all", mode="grid", pool_grid=(4, 4),
        recent_dense_steps=2, answer_end_token_id=bb.tokenizer.eos_token_id)
    plain.eval()
    with torch.no_grad():
        old_logits, old_targets, _ = plain.answer_logits(first_steps, first_record)
    plain.close()
    del plain
    migration.initialize_r32_lora(bb, config["init_checkpoint"])
    # use_cache=True and the complete prefix+suffix graph are intentional.
    # HF checkpointing silently disables cache in training, so prohibit it.
    if hasattr(bb.model, "gradient_checkpointing_disable"):
        bb.model.gradient_checkpointing_disable()
    need(not bool(getattr(bb.model, "is_gradient_checkpointing", False)), "cached_training_requires_HF_checkpointing_disabled")
    net = native.make_protected_state_qa(bb, args.arm, backend, answer_end_token_id=bb.tokenizer.eos_token_id)
    migration_proof = migration.parent_function_parity(net, first_steps, first_record, old_logits, old_targets)
    run_io.atomic_text(out / f"migration-parity-rank{rank}.json", json.dumps(migration_proof, indent=2) + "\n")
    del old_logits, old_targets, first_steps, first_record
    params, groups = helper.parameter_schema(net)
    initial = helper.verify_initialization(net, parent)
    # Authenticate the old release BEFORE external module loading. This alias is
    # outside trace_vl, so later source authentication remains truthful.
    core = module_at("trace_history_attention_training_extension", core_path)
    _bind_history_policy(net, core, torch)
    if rank == 0:
        initial.update(run=run["id"], native_path=net.architecture_config(),
            new_training_policy=PROTOCOL, gradient_checkpointing=False, cached_QA_training=True,
            functional_native_GDN_cache_updates=True, history_core_sha256=sha(core_path),
            parameter_groups={name: {"sha256": training.tensor_digest(values),
                "parameters": sum(p.numel() for p in values.values())} for name, values in groups.items()})
        run_io.ensure_run_manifest(out / "initialization.json", {"id": run["id"], **initial})
    optimizer = torch.optim.AdamW([
        {"params": list(groups["lora"].values()), "lr_multiplier": 1.},
        {"params": list(groups["protected_state"].values()), "lr_multiplier": 10.}], lr=2e-5, weight_decay=0.)
    need(not optimizer.state, "fresh_optimizer_required_before_optional_exact_resume")
    torch.manual_seed(100017)
    torch.cuda.manual_seed_all(100017)
    start, metrics = (0, []) if previous is None else training.restore_checkpoint(
        previous, run["id"], params, optimizer, rank, world)
    wrapped = DDP(net, device_ids=[local], broadcast_buffers=False)
    if rank == 0:
        run_io.atomic_text(out / "metrics.jsonl", "".join(json.dumps(v) + "\n" for v in metrics))
    original_new_cache, previous_cache, cache_events = bb.new_cache, [None], [0]
    def fresh_cache():
        cache = original_new_cache()
        need(cache is not previous_cache[0] and int(cache.get_seq_length()) == 0
             and not getattr(cache, "_trace_protected_state_slots", {}), "fresh_independent_training_QA_cache_required")
        previous_cache[0] = cache
        cache_events[0] += 1
        return cache
    bb.new_cache = fresh_cache
    original_contextual_lm = bb.lm
    gradient_probe = {"enabled": False, "states": {}}
    def observe_lm(self, embeds, positions, **kwargs):
        hidden = original_contextual_lm(embeds, positions, **kwargs)
        context, cache = kwargs.get("protected_state_context"), kwargs.get("cache")
        if gradient_probe["enabled"] and context is not None and context.token_offset == 0 and cache is not None:
            for layer_index in (24, 25, 26):
                layer = cache.layers[layer_index]
                states = getattr(layer, "recurrent_states", {})
                states = states.values() if isinstance(states, dict) else (states,)
                for number, tensor in enumerate(states):
                    if not torch.is_tensor(tensor):
                        continue
                    key = f"native_{layer_index}_{number}"
                    need(tensor.requires_grad, "native_GDN_prefix_final_state_must_retain_autograd")
                    gradient_probe["states"][key] = {"requires_grad": True, "hook_called": False}
                    def receive(grad, key=key):
                        gradient_probe["states"][key].update(hook_called=True,
                            gradient_norm=float(grad.detach().float().norm()), finite=bool(torch.isfinite(grad).all()))
                    tensor.register_hook(receive)
                protected = getattr(cache, "_trace_protected_state_slots", {}).get(layer_index)
                if protected is not None:
                    evidence = protected.evidence
                    key = f"evidence_{layer_index}"
                    need(evidence is not None and evidence.requires_grad, "protected_E_must_retain_prefix_autograd")
                    gradient_probe["states"][key] = {"requires_grad": True, "hook_called": False}
                    def receive_evidence(grad, key=key):
                        gradient_probe["states"][key].update(hook_called=True,
                            gradient_norm=float(grad.detach().float().norm()), finite=bool(torch.isfinite(grad).all()))
                    evidence.register_hook(receive_evidence)
        return hidden
    bb.lm = MethodType(observe_lm, bb)
    began = time.monotonic()
    try:
        for update in range(start, end):
            tick = time.monotonic()
            net.train()
            optimizer.zero_grad(set_to_none=True)
            lr = 2e-5 * (.1 + .9 * .5 * (1 + math.cos(math.pi * update / 1023)))
            for group in optimizer.param_groups:
                group["lr"] = lr * group["lr_multiplier"]
            indices = training.sample_indices(len(rows), update, world, 4, rank, 17)
            prep = time.monotonic()
            batch = samples.batch([rows[index] for index in indices])
            prep_seconds = time.monotonic() - prep
            need(len(batch) == 4, "exact_four_B1_microsteps_per_rank_required")
            loss_sum, tokens, visual, state_proofs, dropped = 0., 0, 0, [], 0
            for micro, (steps, record) in enumerate(batch):
                bb.language_model.train()
                context = wrapped.no_sync() if micro < 3 else nullcontext()
                gradient_probe["enabled"], gradient_probe["states"] = update < 2, {}
                before_cache = cache_events[0]
                # The functional cache context MUST cover backward too: native
                # recurrent state tensors used by autograd must not be overwritten.
                with context, backbone_module.functional_linear_cache():
                    loss, meta = wrapped(steps, record)
                    need(bool(torch.isfinite(loss)), "nonfinite_cached_QA_loss")
                    (loss / 4).backward()
                need(cache_events[0] == before_cache + 1, "one_disposable_cache_per_training_question_required")
                if update < 2:
                    proof = gradient_probe["states"]
                    native_proof = {k: v for k, v in proof.items() if k.startswith("native_")}
                    evidence_proof = {k: v for k, v in proof.items() if k.startswith("evidence_")}
                    need(len(native_proof) == 3 and all(v.get("hook_called") and v.get("finite")
                         and v.get("gradient_norm", 0) > 0 for v in native_proof.values()),
                         "QA_loss_must_backpropagate_through_all_selected_native_GDN_prefix_states")
                    if args.arm == "protected":
                        need(len(evidence_proof) == 3 and all(v.get("hook_called") and v.get("finite")
                             for v in evidence_proof.values()), "QA_loss_graph_must_reach_protected_E_even_at_zero_gate")
                        if update > 0:
                            need(all(v.get("gradient_norm", 0) > 0 for v in evidence_proof.values()),
                                 "trained_nonzero_gates_must_send_QA_gradient_into_E")
                    state_proofs.append(proof)
                need(meta["history_FA_policy"] == "drop_old_visual"
                     and meta["pruned_before_any_question_token"] is True
                     and meta["native_linear_and_protected_states_unchanged"] is True,
                     "restricted_history_training_intervention_required")
                loss_sum += float(loss.detach())
                tokens += meta["answer_tokens"]
                visual += meta["visual_tokens_total"]
                dropped += meta["dropped_visual_tokens"]
                del loss, meta
                previous_cache[0] = None
            need(all(v.grad is not None and bool(torch.isfinite(v.grad).all()) for v in params.values()),
                 "all_LoRA_and_gate_gradients_must_exist_and_be_finite")
            norm = float(torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True))
            lora_norm, gate_norm = training.gradient_norm(groups["lora"]), training.gradient_norm(groups["protected_state"])
            need(math.isfinite(lora_norm) and lora_norm > 0 and math.isfinite(gate_norm) and gate_norm > 0,
                 "both_LoRA_and_gates_must_receive_nonzero_gradients")
            expanded = migration.expanded_capacity_statistics(groups["lora"])
            before = {name: v.detach().clone() for name, v in params.items()}
            optimizer.step()
            deltas = {name: training.parameter_delta_norm(groups[name], before) for name in ("lora", "protected_state")}
            expanded.update(migration.expanded_capacity_statistics(groups["lora"], before))
            del before
            need(all(math.isfinite(v) and v > 0 for v in [*expanded.values(), *deltas.values()]),
                 "new_rank_MLP_LoRA_and_gates_must_actually_update")
            totals = torch.tensor([loss_sum, tokens, visual, dropped], dtype=torch.float64, device=device)
            dist.all_reduce(totals)
            peaks = torch.tensor([torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
                dtype=torch.float64, device=device)
            dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
            entry = {**expanded, "update": update + 1, "loss": float(totals[0]) / 16,
                "answer_tokens": int(totals[1]), "visual_tokens": int(totals[2]),
                "dropped_historical_visual_FA_tokens": int(totals[3]),
                "question_ids_by_rank": training.collective_list([r["id"] for _s, r in batch], world),
                "lr": lr, "gate_lr": lr * 10, "protected_state_arm": args.arm,
                "protected_state_schedule_sha256": run["protected_state_schedule_sha256"],
                "gradient_norm": norm, "lora_gradient_norm_after_clip": lora_norm,
                "protected_state_gradient_norm_after_clip": gate_norm,
                "lora_parameter_update_l2": deltas["lora"], "protected_state_parameter_update_l2": deltas["protected_state"],
                "effective_batch_size": 16, "microbatch_size": 1, "accumulation": 4,
                "cached_QA_training": True, "gradient_checkpointing": False,
                "functional_native_GDN_cache_updates": True, "fresh_QA_cache_per_question": True,
                "history_attention_policy": "drop_old_visual", "constant_memory_streaming_claim": False,
                "seconds_per_update": time.monotonic() - tick,
                "sample_preparation_seconds_rank0": prep_seconds,
                "wall_seconds_this_invocation": time.monotonic() - began,
                "vision_cache_hits_rank0": samples.hits, "vision_cache_writes_rank0": samples.persisted_writes,
                "vision_cache_legacy_hits_rank0": samples.legacy_hits,
                "vision_cache_skipped_writes_rank0": samples.skipped_writes,
                "peak_allocated_gib_max": float(peaks[0]) / (1 << 30),
                "peak_reserved_gib_max": float(peaks[1]) / (1 << 30)}
            metrics.append(entry)
            if update < 2:
                run_io.atomic_text(out / f"cached-gradient-update{update + 1}-rank{rank}.json",
                    json.dumps({"run": run["id"], "update": update + 1, "passed": True,
                        "fresh_cache_events": 4, "native_GDN_prefix_state_autograd": True,
                        "protected_E_autograd": args.arm == "protected", "microstep_proofs": state_proofs}, indent=2) + "\n")
            if rank == 0:
                with (out / "metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(entry) + "\n")
                print(json.dumps(entry), flush=True)
            if (update + 1) % 64 == 0 or update + 1 == end:
                training.save_checkpoint(out, update + 1, run["id"], bb, params, optimizer, rank, world, metrics)
                if rank == 0:
                    retire_owned_checkpoints(out, run["id"], out / f"checkpoint-{update + 1:06d}",
                        training, sha(args.config))
                dist.barrier()
        final = training.latest_checkpoint(out, run["id"])
        receipt = training.checked_checkpoint(final, run["id"])
        if rank == 0:
            run_io.atomic_text(out / "status.json", json.dumps({"completed": receipt["update"] == 1024,
                "run": run["id"], "update": receipt["update"], "target_updates": 1024,
                "checkpoint": final.name, "world_size": 4, "protected_state_arm": args.arm,
                "history_attention_policy": "drop_old_visual", "new_training_policy": PROTOCOL,
                "trainable_parameters": sum(v.numel() for v in params.values()),
                "adapter_sha256": receipt["adapter_sha256"]}, indent=2) + "\n")
    finally:
        bb.lm = original_contextual_lm
        bb.new_cache = original_new_cache
        net.close()
        dist.destroy_process_group()
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    main()
