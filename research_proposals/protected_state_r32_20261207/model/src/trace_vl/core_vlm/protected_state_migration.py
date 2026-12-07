"""Explicit common-parent r8 to r32+MLP LoRA migration; no visual changes."""
from __future__ import annotations

from pathlib import Path
import torch

RANK, ALPHA, OLD_RANK, OLD_ALPHA = 32, 64, 8, 16
TARGETS = (r".*language_model.*\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
           r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate_proj|up_proj|down_proj))")


def expand_pair(old_a, old_b, new_a, new_b):
    """Preserve old delta; nonzero new A and zero B keep new directions live."""
    if (old_a.ndim != 2 or old_b.ndim != 2 or old_a.shape[0] != OLD_RANK
            or old_b.shape[1] != OLD_RANK or new_a.shape != (RANK, old_a.shape[1])
            or new_b.shape != (old_b.shape[0], RANK)):
        raise ValueError("rank_migration_pair_shape_differs")
    with torch.no_grad():
        new_a[:OLD_RANK].copy_(old_a)
        new_b.zero_()
        new_b[:, :OLD_RANK].copy_(old_b)
    if (not torch.equal(new_a[:OLD_RANK].detach().cpu(), old_a.detach().cpu())
            or not torch.equal(new_b[:, :OLD_RANK].detach().cpu(), old_b.detach().cpu())
            or not bool(torch.count_nonzero(new_a[OLD_RANK:]))
            or bool(torch.count_nonzero(new_b[:, OLD_RANK:]))):
        raise ValueError("rank_migration_initialization_differs")


def initialize_r32_lora(bb, parent_checkpoint):
    """Replace authenticated parent adapters without merging BF16 base weights."""
    from peft import LoraConfig, get_peft_model
    from .train import tensor_digest
    from .protected_state_training import PARENT_PARAMETER_SHA, require
    if bb.peft is None:
        bb.add_lora(OLD_RANK, OLD_ALPHA, dropout=0., adapter=str(Path(parent_checkpoint) / "adapter"))
    cfg = bb.peft.peft_config["default"]
    require(cfg.r == OLD_RANK and cfg.lora_alpha == OLD_ALPHA and not cfg.use_rslora,
            "actual_common_parent_rank8_alpha16_required")
    old = {name: value.detach().cpu().clone() for name, value in bb.model.named_parameters() if "lora_" in name}
    require(tensor_digest({"lm_model." + name: value for name, value in old.items()}) == PARENT_PARAMETER_SHA,
            "common_parent_loaded_lora_bytes_differ")
    # unload() removes wrappers without folding adapter deltas into BF16 weights.
    bb.model = bb.peft.unload()
    bb.peft = None
    torch.manual_seed(170032)
    torch.cuda.manual_seed_all(170032)
    cfg = LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=0., bias="none", target_modules=TARGETS)
    bb.peft = get_peft_model(bb.model, cfg)
    new = {name: value for name, value in bb.model.named_parameters() if "lora_" in name}
    require(set(old) <= set(new), "common_parent_lora_module_names_changed")
    pairs = 0
    for name, old_a in old.items():
        if ".lora_A." not in name:
            continue
        b_name = name.replace(".lora_A.", ".lora_B.")
        expand_pair(old_a, old[b_name], new[name], new[b_name])
        pairs += 1
    mlp = {name: value for name, value in new.items() if ".mlp." in name}
    require(mlp and all(".lora_A." in name or ".lora_B." in name for name in new),
            "explicit_r32_projection_and_MLP_lora_required")
    require(all(not bool(torch.count_nonzero(value)) for name, value in mlp.items() if ".lora_B." in name),
            "new_MLP_must_have_zero_initial_delta")
    split_count = install_rank_preserving_forwards(bb)
    proof = {"passed": True, "old_rank": OLD_RANK, "new_rank": RANK,
             "arithmetic_policy": "parent-rank8-plus-added-rank24-split-GEMM-v1",
             "split_forward_modules": split_count,
             "old_alpha": OLD_ALPHA, "new_alpha": ALPHA, "scale": ALPHA / RANK,
             "parent_subblocks_exact": True, "new_A_nonzero": True, "new_B_zero": True,
             "new_MLP_B_zero": True, "initial_delta_preserved": True,
             "old_module_pairs": pairs, "new_MLP_tensors": len(mlp),
             "parent_lora_sha256": PARENT_PARAMETER_SHA,
             "migrated_lora_sha256": tensor_digest({"lm_model." + name: value for name, value in new.items()}),
             "base_weights_merged": False, "fresh_optimizer": True}
    bb._r32_lora_migration = proof
    return proof


@torch.no_grad()
def parent_function_parity(net, steps, record, expected, expected_targets):
    flags = [(module, module.training) for module in net.modules()]
    try:
        net.eval()
        actual, targets, _ = net.answer_logits(steps, record)
        tolerance = .25 if net.bb.dtype == torch.bfloat16 else 1e-5
        gap = float((actual - expected).abs().max())
        if (not torch.equal(targets, expected_targets) or not torch.isfinite(actual).all() or gap > tolerance):
            raise ValueError("rank_migration_parent_QA_function_parity_failed")
        return {"passed": True, "targets_exact": True, "max_abs_logit_gap": gap,
                "tolerance": tolerance, "old_rank": OLD_RANK, "new_rank": RANK,
                "scope": "Same TRAIN observation and original labels; actual old-r8 vs migrated-r32 initial all-vocab logits"}
    finally:
        for module, training in flags:
            module.training = training


def expanded_capacity_statistics(lora, before=None):
    """Measure the actually added rank directions and MLP, separately from old LoRA."""
    mlp = {name: value for name, value in lora.items() if ".mlp." in name}
    def norm(parts):
        return float(torch.stack([value.detach().float().square().sum() for value in parts]).sum().sqrt())
    rank = [(name, value) for name, value in lora.items() if ".mlp." not in name and ".lora_B." in name]
    if before is None:
        return {"new_rank_gradient_norm_after_clip": norm(value.grad[:, OLD_RANK:] for _, value in rank),
                "mlp_gradient_norm_after_clip": norm(value.grad for value in mlp.values())}
    return {"new_rank_parameter_update_l2": norm(value[:, OLD_RANK:] - before[name][:, OLD_RANK:]
                                                for name, value in rank),
            "mlp_parameter_update_l2": norm(value - before[name] for name, value in mlp.items())}


def install_pair_forwards(a, b):
    """Keep the parent rank8 GEMM shape/layout while learning all rank32 weights."""
    from types import MethodType
    from torch.nn import functional as F
    if a.weight.shape[0] != RANK or b.weight.shape[1] != RANK:
        raise ValueError("rank_preserving_forward_requires_rank32_pair")
    if getattr(a, "_trace_split_rank", None) == OLD_RANK:
        return

    def a_forward(layer, value):
        old_bias = None if layer.bias is None else layer.bias[:OLD_RANK]
        new_bias = None if layer.bias is None else layer.bias[OLD_RANK:]
        old = F.linear(value, layer.weight[:OLD_RANK].contiguous(), old_bias)
        added = F.linear(value, layer.weight[OLD_RANK:].contiguous(), new_bias)
        return torch.cat((old, added), dim=-1)

    def b_forward(layer, value):
        old = F.linear(value[..., :OLD_RANK].contiguous(),
                       layer.weight[:, :OLD_RANK].contiguous(), layer.bias)
        added = F.linear(value[..., OLD_RANK:].contiguous(),
                         layer.weight[:, OLD_RANK:].contiguous(), None)
        return old + added

    a.forward, b.forward = MethodType(a_forward, a), MethodType(b_forward, b)
    a._trace_split_rank = b._trace_split_rank = OLD_RANK


def install_rank_preserving_forwards(bb):
    """Install for both migration and checkpoint load; MLP adapters stay native."""
    count = 0
    for name, module in bb.model.named_modules():
        if ("language_model" not in name or ".mlp." in name
                or not hasattr(module, "lora_A") or not hasattr(module, "lora_B")
                or "default" not in module.lora_A or "default" not in module.lora_B):
            continue
        install_pair_forwards(module.lora_A["default"], module.lora_B["default"])
        count += 1
    if count != 104:
        raise ValueError("rank_preserving_projection_module_count_differs")
    bb._r32_split_forward_modules = count
    return count
