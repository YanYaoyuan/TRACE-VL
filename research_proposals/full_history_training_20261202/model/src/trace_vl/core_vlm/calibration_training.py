"""Explicit F256 continuation admission for the matched calibration pilot.

This new release never mutates a previous experiment. The curriculum and
optimizer are common to all three arms; only the declared calibration differs.
"""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import torch

COMMON_F256 = {
    "run": "6e8e3dc0c567365a7d73a9ee89339cb6ff620c7a8473ba6dd6aa6720d07a8d0d",
    "update": 256,
    "adapter_sha256": "38a48bf1dfad0f40db0340708f7698fb1aa896aa39f22b43fecfdb55178de19d",
}
POLICY = "native-uniform-causal-cap128-min4-v1"
MODES = ("none", "unnormalized", "conserved")


def validate_arguments(args):
    mode = getattr(args, "native_calibration", "none")
    factor = getattr(args, "calibration_lr_factor", 50.)
    if mode not in MODES or not math.isfinite(factor) or factor <= 0:
        raise ValueError("invalid native calibration mode or learning-rate factor")
    enabled = getattr(args, "allow_native_calibration_migration", False)
    if mode != "none" and not enabled:
        raise ValueError("calibration requires explicit authenticated F256 migration")
    if not enabled:
        return False
    if (not getattr(args, "init_checkpoint", None)
            or getattr(args, "allow_native_observation_migration", False)
            or getattr(args, "native_observation_policy", "strict") != POLICY
            or getattr(args, "native_prefix", "all") != "all"
            or args.steps != 64 or args.mode != "grid" or list(args.pool_grid) != [4, 4]
            or args.rank != 8 or args.pixels != 65536
            or getattr(args, "recent_dense_steps", 0) != 2
            or getattr(args, "timestamp_policy", None) != "native-index-fps"
            or getattr(args, "side_attention", "none") != "none"
            or getattr(args, "temporal", "none") != "none"
            or getattr(args, "preservation_teacher", False)
            or getattr(args, "preservation_weight", 0.) != 0.
            or getattr(args, "microbatch_size", 1) != 1
            or args.updates != 256 or args.accumulation != 4 or args.seed != 17
            or args.lr != 2e-5 or factor != 50.
            or getattr(args, "examples", 0) != 0
            or not getattr(args, "training_media_index", None)
            or not getattr(args, "feature_cache", None)):
        raise ValueError("F256 calibration pilot requires capped native F/grid4/recent2 and QA CE only")
    return True


def validate_curriculum(rows, args, world):
    """All arms use one complete balanced pass; no training-output selection."""
    if (world != 4 or len(rows) != 4096 or len({row["id"] for row in rows}) != 4096
            or Counter(row.get("mixture_family") for row in rows) != {"general": 2048, "temporal": 2048}
            or args.updates * world * args.accumulation * args.microbatch_size != len(rows)):
        raise ValueError("calibration pilot requires the common balanced 4096-QA one-pass schedule on four ranks")


def initial_checkpoint(args, previous, record):
    """Authenticate a plain native F256 parent; never load its optimizer."""
    if not validate_arguments(args):
        raise ValueError("explicit F256 calibration migration is required")
    if any(record.get(key) != value for key, value in COMMON_F256.items()):
        raise ValueError("common authenticated F256 checkpoint identity differs")
    config = previous["config"]
    if previous.get("id") != COMMON_F256["run"]:
        raise ValueError("common F256 parent run identity differs")
    expected = {"mode": "grid", "pool_grid": [4, 4], "rank": 8, "steps": 64,
                "pixels": 65536, "timestamp_policy": "native-index-fps"}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("parent native F observation or LoRA configuration differs")
    if (config.get("native_prefix", "all") != "all"
            or config.get("recent_dense_steps", 0) != 2
            or config.get("side_attention", "none") != "none"
            or config.get("temporal", "none") != "none"
            or config.get("native_calibration", "none") != "none"
            or config.get("preservation_teacher", False)
            or config.get("native_observation_policy", "strict") != "strict"):
        raise ValueError("parent must be the completed plain native F256, without side modules")
    return {**record, "parent_run": previous["id"], "parent_configuration": config,
            "interface_migration": "native F256 strict64 to capped-max64; fresh optimizer and zero calibration",
            "native_calibration_migration": {
                "authorized": True, "parent_update": 256, "from_steps": 64, "to_maximum_steps": 64,
                "from_observation_policy": "strict", "to_observation_policy": POLICY,
                "minimum_actual_frames": 4, "maximum_actual_frames": 128,
                "optimizer_reused": False, "calibration": args.native_calibration,
                "new_calibration_parameters": 0 if args.native_calibration == "none" else 65792}}


def verify_loaded_initialization(args, parameters):
    """The PEFT adapter must equal every authenticated parent training tensor."""
    from .train import tensor_digest

    state = torch.load(Path(args.init_checkpoint) / "training.pt", map_location="cpu", weights_only=True)
    saved = state.get("parameters", {})
    lora = {name: value for name, value in parameters.items() if "lora_" in name}
    if (not saved or set(saved) != set(lora)
            or state.get("run") != COMMON_F256["run"] or state.get("update") != 256
            or tensor_digest(saved) != COMMON_F256["adapter_sha256"]):
        raise ValueError("common F256 parent trainable tensors differ")
    for name, value in lora.items():
        old = saved[name]
        if (old.shape != value.shape or old.dtype != value.dtype
                or not bool(torch.isfinite(old).all())
                or not torch.equal(old, value.detach().cpu())):
            raise ValueError("loaded F256 LoRA is not an exact copy")
    calibration = {name: value for name, value in parameters.items() if name.startswith("calibrators.")}
    expected = 0 if args.native_calibration == "none" else 65792
    if sum(value.numel() for value in calibration.values()) != expected:
        raise ValueError("calibration parameter budget differs")
    if any(value.dtype != torch.float32 or bool(torch.count_nonzero(value)) for value in calibration.values()):
        raise ValueError("calibration must start as exact FP32 zero")
    return {"parent_lora_sha256": tensor_digest(saved), "loaded_lora_sha256": tensor_digest(lora),
            "parent_lora_exact": True, "calibration_zero": True,
            "added_parameters": expected, "fresh_optimizer": True}


def gradient_audit(parameters):
    """Zero is valid for history-free/one-history-block cases; None is not.

    Engineering admission separately requires all tensors to have nonzero QA
    gradients on a long example. The trainer never invents a signal on shorts.
    """
    result = {}
    for name, value in parameters.items():
        if value.grad is None or not bool(torch.isfinite(value.grad).all()):
            raise RuntimeError("calibrator parameter is unused or has nonfinite QA gradient")
        result[name] = float(value.grad.detach().float().norm())
    return result


def make_optimizer(groups, lr, factor):
    """Two disjoint parameter groups; a native control allocates none extra."""
    if groups["temporal"] or not groups["lora"]:
        raise ValueError("calibration pilot requires LM LoRA and no temporal/side module")
    all_parameters = [value for values in groups.values() for value in values.values()]
    if len(all_parameters) != len({id(value) for value in all_parameters}):
        raise ValueError("optimizer parameter groups overlap")
    if not all(math.isfinite(value) and value > 0 for value in (lr, factor)):
        raise ValueError("finite positive optimizer rates required")
    optimizer_groups = [{"params": list(groups["lora"].values()), "lr": lr, "lr_multiplier": 1.}]
    if groups["calibration"]:
        optimizer_groups.append({"params": list(groups["calibration"].values()), "lr": lr * factor,
                                 "lr_multiplier": factor})
    return torch.optim.AdamW(optimizer_groups, lr=lr, weight_decay=0.)


@torch.no_grad()
def validate_initial_native(net, steps, record):
    """Exact zero-init teacher/EOS and matched cached-generation parity.

    The same patched LM serves the control with no calibration_context, which
    invokes its captured original native attention. Every mixed train/eval flag
    is restored. No answer is embedded into the cached-generation comparison.
    """
    from .native_recent import NativePathVideoQALoss
    from .train import tensor_digest

    if not hasattr(net, "calibrators") or any(bool(torch.count_nonzero(p)) for p in net.calibrators.parameters()):
        raise ValueError("initial calibration parity requires exact zero coefficients")
    if net.answer_end_token_id is None:
        raise ValueError("native calibration parity requires the declared answer EOS")
    flags, seen = [], set()
    for root in (net, net.bb.model, net.bb.language_model):
        for module in root.modules():
            if id(module) not in seen:
                seen.add(id(module))
                flags.append((module, module.training))
    parameter_digest = tensor_digest({name: p for name, p in net.named_parameters() if p.requires_grad})
    try:
        net.eval()
        net.bb.model.eval()
        control = NativePathVideoQALoss(net.bb, mode="grid", pool_grid=(4, 4), recent_dense_steps=2,
                                        answer_end_token_id=net.answer_end_token_id)
        left = net.prefix(steps, record)
        right = control.prefix(steps, record)
        if not torch.equal(left[0], right[0]) or not torch.equal(left[1], right[1]) or left[2].pos != right[2].pos:
            raise RuntimeError("calibration changed the native prefix or M-RoPE coordinates")
        logits, targets, info = net.answer_logits(steps, record)
        reference, expected, _ = control.answer_logits(steps, record)
        if not torch.equal(targets, expected) or not torch.equal(logits, reference):
            raise RuntimeError("zero calibration teacher-forced full-vocabulary/EOS parity is not exact")
        generated, first = net.generate_native(steps, record, max_new_tokens=8,
            eos_ids=net.answer_end_token_id, return_first_logits=True)
        baseline, baseline_first = control.generate_native(steps, record, max_new_tokens=8,
            eos_ids=net.answer_end_token_id, return_first_logits=True)
        if generated != baseline or not torch.equal(first, baseline_first):
            raise RuntimeError("zero calibration cached raw-greedy/full-vocabulary parity is not exact")
        if parameter_digest != tensor_digest({name: p for name, p in net.named_parameters() if p.requires_grad}):
            raise RuntimeError("parity execution mutated trainable parameters")
        return {"passed": True, "protocol": "native-calibration-exact-initial-parity-v1",
                "teacher_forced_max_all_vocab_logit_gap": 0., "cached_max_all_vocab_logit_gap": 0.,
                "prefix_exact": True, "target_ids_equal": True, "eos_included": True,
                "raw_greedy_equal": True, "generated_tokens": len(generated["token_ids"]),
                "parameters_unchanged": True, "observed_blocks": len(steps),
                "historical_blocks": max(len(steps) - 2, 0), "sequence_tokens": info["sequence_tokens"]}
    finally:
        for module, training in flags:
            module.training = training
