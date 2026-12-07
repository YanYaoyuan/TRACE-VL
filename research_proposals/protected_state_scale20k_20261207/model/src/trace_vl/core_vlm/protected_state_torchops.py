"""Functional tensor operations for the protected-state QA prototype.

This module owns no model-global or module-global question state. The caller
passes an immutable phase descriptor and replaces a private per-cache slot.
The native convolution and native recurrence remain independent and unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import torch
from torch import nn


@dataclass(frozen=True)
class ProtectedStateContext:
    """Absolute QA boundary and the first token offset of this LM call."""

    boundary: int
    token_offset: int = 0

    def validate(self, sequence_tokens: int) -> None:
        if (type(self.boundary) is not int or self.boundary < 1
                or type(self.token_offset) is not int or self.token_offset < 0
                or type(sequence_tokens) is not int or sequence_tokens < 1):
            raise ValueError("invalid immutable protected-state phase context")

    def qa_start(self, sequence_tokens: int) -> int:
        self.validate(sequence_tokens)
        return min(sequence_tokens, max(0, self.boundary - self.token_offset))


@dataclass(frozen=True)
class ProtectedLayerState:
    """Functional private state; tensors are never updated in place here."""

    evidence: torch.Tensor | None
    scratch: torch.Tensor | None
    processed_tokens: int
    boundary: int


def _call_rule(rule: Callable, q, k, v, g, beta, initial):
    # Clone the input state without detaching its graph: kernels/cache updates
    # are not permitted to overwrite the protected evidence or a saved Q.
    value = None if initial is None else initial.clone()
    return rule(q, k, v, g=g, beta=beta, initial_state=value,
                output_final_state=True, use_qk_l2norm_in_kernel=True)


def protected_raw_readout(q, k, v, g, beta, native_output, *, context,
                          state=None, rule: Callable, normalizer: Callable):
    """Return raw protected readout and a new E/Q slot, preserving native output.

    Inputs use the native [batch,time,value-head,head-dimension] convention.
    The native rule supplies exactly the same normalization/decay/write update
    for E and Q. E stops updating at the QA boundary, remains differentiable,
    and is read additively; Q starts from zero there. Prefix outputs are native.
    """
    if not isinstance(context, ProtectedStateContext):
        raise ValueError("explicit immutable protected context required")
    if q.ndim != 4 or k.shape != q.shape or v.ndim != 4:
        raise ValueError("native q/k/v must be rank-four tensors")
    batch, length, heads, key_dim = q.shape
    context.validate(length)
    if (batch != 1 or v.shape[:3] != q.shape[:3]
            or native_output.shape != v.shape or g.shape != q.shape[:3]
            or beta.shape != q.shape[:3]):
        raise ValueError("protected prototype requires one unpadded native sequence")
    if state is None:
        if context.token_offset != 0:
            raise ValueError("private protected cache missing earlier tokens")
        evidence = scratch = None
    else:
        if (not isinstance(state, ProtectedLayerState)
                or state.boundary != context.boundary
                or state.processed_tokens != context.token_offset):
            raise ValueError("protected cache boundary/offset differs")
        evidence, scratch = state.evidence, state.scratch
    prefix = context.qa_start(length)
    if prefix:
        if scratch is not None:
            raise ValueError("a completed QA phase cannot return to visual prefix")
        _, evidence = _call_rule(rule, q[:, :prefix], k[:, :prefix],
                                v[:, :prefix], g[:, :prefix], beta[:, :prefix], evidence)
        evidence = evidence.clone()
    if length == prefix:
        output = native_output
    else:
        if evidence is None:
            raise ValueError("protected evidence must exist before QA readout")
        if evidence.shape != (batch, heads, key_dim, v.shape[-1]):
            raise ValueError("native protected evidence matrix shape differs")
        if scratch is None:
            scratch = torch.zeros_like(evidence)
        text_out, scratch = _call_rule(rule, q[:, prefix:], k[:, prefix:],
                                      v[:, prefix:], g[:, prefix:], beta[:, prefix:], scratch)
        # This is the query normalization used by the authenticated torch GDN
        # rule; it is applied once to the additive, non-decaying evidence read.
        query = normalizer(q[:, prefix:].float(), dim=-1, eps=1e-6)
        query = query / math.sqrt(key_dim)
        evidence_out = torch.einsum("bthk,bhkv->bthv", query, evidence.float())
        text_out = (text_out.float() + evidence_out).to(native_output.dtype)
        output = torch.cat((native_output[:, :prefix], text_out), dim=1)
    if not bool(torch.isfinite(output).all()):
        raise RuntimeError("nonfinite protected state readout")
    result = ProtectedLayerState(evidence, scratch,
                                context.token_offset + length, context.boundary)
    return output, result


class ProtectedHeadGate(nn.Module):
    """Equal-capacity QA-only gates applied AFTER native per-head norm."""

    def __init__(self, hidden_size: int, value_heads: int, arm: str):
        super().__init__()
        if arm not in ("protected", "capacity"):
            raise ValueError("explicit protected/capacity arm required")
        if min(hidden_size, value_heads) < 1:
            raise ValueError("positive native gate dimensions required")
        self.arm = arm
        self.value_heads = value_heads
        self.gate = nn.Linear(hidden_size, value_heads, bias=True)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, hidden, normalized_base, normalized_protected, context):
        if not isinstance(context, ProtectedStateContext):
            raise ValueError("explicit protected context required for gate")
        if (hidden.ndim != 3 or normalized_base.ndim != 4
                or normalized_base.shape[:2] != hidden.shape[:2]
                or normalized_base.shape[2] != self.value_heads):
            raise ValueError("post-norm native head shape differs")
        prefix = context.qa_start(hidden.shape[1])
        if self.arm == "protected":
            if normalized_protected.shape != normalized_base.shape:
                raise ValueError("protected/base post-norm shapes differ")
            delta = normalized_protected - normalized_base
        else:
            delta = normalized_base
        if not bool(torch.isfinite(delta).all() & torch.isfinite(normalized_base).all()):
            raise RuntimeError("gate requires finite post-norm values")
        gate = self.gate(hidden.to(self.gate.weight.dtype)).tanh().to(normalized_base.dtype)
        active = torch.arange(hidden.shape[1], device=hidden.device) >= prefix
        mixed = normalized_base + gate[..., None] * delta
        return torch.where(active[None, :, None, None], mixed, normalized_base)
