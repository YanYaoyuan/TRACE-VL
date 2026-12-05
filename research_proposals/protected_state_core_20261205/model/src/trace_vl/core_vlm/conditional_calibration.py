"""Conditional native-attention prototype; never deploy without outcome admission.

The original native attention backend runs unchanged. A zero-at-initialization
residual redistributes its explicit FP32 reference weights. This preserves the
historical partition algebraically at fixed Q/K/V, not bitwise fused-backend
weights or downstream perception. No values, positions or cache entries move.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import inspect
import math
from dataclasses import dataclass, replace
from pathlib import Path
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

HF_VERSION = "5.20.2"
LAYERS = (15, 27)
CENTERS_SECONDS = (0., 1., 2., 4., 8., 16., 64., 256.)


@dataclass(frozen=True)
class CalibrationContext:
    """Immutable metadata, never trainable tensors or a question/answer cache.

    Each historical key's fixed prefix slot carries its source block index;
    -1 denotes text/current keys. Appended generated-text slots are implicitly
    -1. Intervals contain actual two-frame PTS, not token/RoPE positions. Active
    queries describe only THIS invocation (prefill, teacher forcing, or decode).
    Dynamic, append-only, unpadded cache execution is the supported integration.
    """

    history_block_ids: tuple[tuple[int, ...], ...]
    block_intervals: tuple[tuple[tuple[float, float], ...], ...]
    cutoffs: tuple[float, ...]
    active_queries: tuple[tuple[bool, ...], ...]

    def __post_init__(self):
        fields = (self.history_block_ids, self.block_intervals, self.cutoffs, self.active_queries)
        if any(type(value) is not tuple for value in fields) or not self.cutoffs:
            raise ValueError("context fields must be nonempty batch tuples")
        if any(len(value) != len(self.cutoffs) for value in fields):
            raise ValueError("context batch dimensions differ")
        for ids, intervals, cutoff, active in zip(*fields, strict=True):
            if (type(ids) is not tuple or type(intervals) is not tuple or type(active) is not tuple
                    or type(cutoff) not in (int, float) or not math.isfinite(cutoff) or cutoff < 0
                    or any(type(value) is not bool for value in active)
                    or any(type(value) is not int or not -1 <= value < len(intervals) for value in ids)):
                raise ValueError("invalid immutable context IDs, cutoff, or active mask")
            previous = -1.
            for interval in intervals:
                if (type(interval) is not tuple or len(interval) != 2
                        or any(type(value) not in (int, float) or not math.isfinite(value) for value in interval)
                        or not previous < interval[0] < interval[1] <= cutoff):
                    raise ValueError("historical source intervals must be distinct chronological completed pairs")
                previous = interval[1]
            if {value for value in ids if value >= 0} != set(range(len(intervals))):
                raise ValueError("each declared historical source block must own prefix keys")

    def with_active_queries(self, active):
        return replace(self, active_queries=tuple(tuple(row) for row in active))


def _repeat_kv(tensor, heads):
    batch, kv_heads, length, width = tensor.shape
    if heads % kv_heads:
        raise ValueError("query heads must be an integer multiple of KV heads")
    repeats = heads // kv_heads
    return tensor[:, :, None].expand(batch, kv_heads, repeats, length, width).reshape(batch, heads, length, width)


def _mask_rows(mask, batch, selected, heads, qlen, klen, device):
    positions = torch.as_tensor(selected, device=device) + klen - qlen
    causal = torch.arange(klen, device=device)[None] <= positions[:, None]
    allowed = causal[None].expand(heads, -1, -1)
    additive = None
    if mask is not None:
        if (not isinstance(mask, torch.Tensor) or mask.ndim != 4 or mask.shape[-1] < klen
                or mask.shape[-2] not in (1, qlen) or mask.shape[1] not in (1, heads)
                or mask.device != device):
            raise ValueError("only native broadcastable four-dimensional attention masks are supported")
        row = mask[batch if mask.shape[0] > 1 else 0, :, :, :klen]
        row = row.expand(heads, qlen, klen)[:, selected]
        if row.dtype == torch.bool:
            permitted = row
        elif torch.is_floating_point(row):
            if bool(torch.isnan(row).any() | torch.isposinf(row).any()):
                raise ValueError("native mask contains NaN or positive infinity")
            # HF's negative dtype-min and -inf denote absent keys. Other finite
            # additive biases remain part of the same explicit reference logits.
            permitted = row > -10000
            additive = row
        else:
            raise ValueError("native attention mask must be boolean or floating")
        if bool((permitted & ~allowed).any()):
            raise ValueError("supplied native mask admits future sequence keys")
        allowed = allowed & permitted
    return allowed, additive


def _safe_softmax(scores, allowed):
    has_keys = allowed.any(-1, keepdim=True)
    safe = torch.where(has_keys, scores.masked_fill(~allowed, -torch.inf), torch.zeros_like(scores))
    return safe.softmax(-1) * allowed.to(scores.dtype)


class HistoricalCalibration(nn.Module):
    """Two modes, identical active parameters; return delta[B,Q,H,D].

    With native weights a and H historical visual keys, conserved mode retains
    sum_H(a) and every non-H weight at this query/head. Unnormalized mode is the
    identical b added without historical log-partition subtraction. Both use
    expm1 residuals so zero coefficients yield exact zero without skipping the
    autograd path. No zero output gate or learned value projection is added.
    """

    def __init__(self, heads=16, head_dim=256, mode="conserved"):
        super().__init__()
        if type(heads) is not int or heads < 1 or type(head_dim) is not int or head_dim < 2:
            raise ValueError("positive head dimensions required")
        if mode not in ("conserved", "unnormalized"):
            raise ValueError("mode must be conserved or unnormalized")
        self.heads, self.head_dim, self.mode = heads, head_dim, mode
        self.weight = nn.Parameter(torch.zeros(heads, 8, head_dim))
        self.bias = nn.Parameter(torch.zeros(heads, 8))

    def forward(self, query_pre_rope, query, key, value, context, attention_mask=None,
                scaling=None, *, return_audit=False):
        if not isinstance(context, CalibrationContext):
            raise ValueError("an explicit immutable CalibrationContext is required")
        if (any(not isinstance(x, torch.Tensor) or x.ndim != 4 or not torch.is_floating_point(x)
                for x in (query_pre_rope, query, key, value))
                or query_pre_rope.shape != query.shape or key.shape != value.shape
                or query.shape[:2] != (len(context.cutoffs), self.heads)
                or query.shape[-1] != self.head_dim or key.shape[-1] != self.head_dim
                or key.shape[0] != query.shape[0] or key.shape[1] < 1
                or any(x.device != self.weight.device for x in (query_pre_rope, query, key, value))):
            raise ValueError("native Q/K/V dimensions, devices or batch differ")
        batch, heads, qlen, width = query.shape
        klen = key.shape[2]
        if qlen < 1 or klen < qlen or any(len(row) != qlen for row in context.active_queries):
            raise ValueError("query masks must match this append-only invocation")
        if self.weight.dtype not in (torch.float32, torch.float64):
            raise ValueError("keep the small calibrator in FP32 (FP64 is allowed for CPU contracts)")
        if attention_mask is not None and (not isinstance(attention_mask, torch.Tensor)
                                            or attention_mask.ndim != 4
                                            or attention_mask.shape[0] not in (1, batch)):
            raise ValueError("native attention-mask batch differs")
        scale = width ** -.5 if scaling is None else scaling
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("finite positive native score scaling required")
        keys, values = _repeat_kv(key, heads), _repeat_kv(value, heads)
        dtype, device = self.weight.dtype, query.device
        deltas, audits = [], []
        for index in range(batch):
            selected = [i for i, active in enumerate(context.active_queries[index]) if active]
            # A training window with no active/history keys has zero signal but
            # retains graph paths. Qualified 128-frame TRAIN has both present.
            empty = query[index].transpose(0, 1) * 0 + (self.weight.sum() + self.bias.sum()) * 0
            if not selected:
                deltas.append(empty)
                audits.append({"selected_query_indices": (), "active": False})
                continue
            ids = context.history_block_ids[index]
            if any(value >= 0 for value in ids[klen:]):
                raise ValueError("context contains historical keys not yet present in the native cache")
            key_ids = torch.tensor(ids[:klen] + (-1,) * max(0, klen - len(ids)), device=device)
            historical = key_ids >= 0
            intervals = context.block_intervals[index]
            phi = torch.zeros((klen, 8), dtype=dtype, device=device)
            if intervals:
                midpoint = torch.tensor([(a + b) / 2 for a, b in intervals], dtype=torch.float64, device=device)
                age = torch.log1p(context.cutoffs[index] - midpoint)
                centers = torch.tensor(CENTERS_SECONDS, dtype=torch.float64, device=device).log1p()
                features = torch.exp(-((age[:, None] - centers[None]) / math.log(4)).square()) / math.sqrt(8)
                phi = torch.where(historical[:, None], features[key_ids.clamp_min(0)].to(dtype), phi)
            query_indices = torch.tensor(selected, device=device)
            q0 = F.normalize(query_pre_rope[index].index_select(1, query_indices).to(dtype), dim=-1)
            coefficients = torch.einsum("hqd,hfd->hqf", q0, self.weight) + self.bias[:, None]
            bias = 2 * torch.tanh(torch.einsum("hqf,kf->hqk", coefficients, phi))
            scores = torch.matmul(query[index].index_select(1, query_indices).to(dtype),
                                  keys[index].to(dtype).transpose(-1, -2)) * scale
            allowed, additive = _mask_rows(attention_mask, index, selected, heads, qlen, klen, device)
            if additive is not None:
                scores = scores + additive.to(dtype)
            native = _safe_softmax(scores, allowed)
            hmask = historical[None, None] & allowed
            history_mass = (native * hmask).sum(-1, keepdim=True)
            change = torch.expm1(bias) * hmask
            if self.mode == "conserved":
                conditional = _safe_softmax(scores, hmask)
                mean = (conditional * change).sum(-1, keepdim=True)
                delta_weights = native * hmask * (change - mean) / (1 + mean)
            else:
                mean = (native * change).sum(-1, keepdim=True)
                delta_weights = native * (change - mean) / (1 + mean)
            correction = torch.matmul(delta_weights, values[index].to(dtype)).transpose(0, 1).to(query.dtype)
            deltas.append(empty.index_add(0, query_indices, correction))
            if return_audit:
                audits.append({"active": True, "selected_query_indices": tuple(selected),
                               "native_weights": native, "calibrated_weights": native + delta_weights,
                               "bias": bias, "history_mask": hmask, "history_mass": history_mass,
                               "sequence_query_offset": klen - qlen})
        delta = torch.stack(deltas)
        return (delta, audits) if return_audit else delta


class PatchHandle:
    def __init__(self, owner, methods, identity):
        self.owner, self.methods, self.identity = owner, methods, identity

    def close(self):
        for module, original in reversed(self.methods):
            if getattr(module, "_trace_calibration_owner", None) == self.owner:
                module.forward = original
                del module._trace_calibration_owner
        self.methods.clear()


def install_calibration(backbone, calibrators, *, strict_hf=True):
    """Patch model instances only; never site-packages, native params or cache.

    This is intentionally pinned to actual HF5.20.2 SDPA, dropout0 and
    non-sliding DynamicCache. Callers must compare the returned observed source
    hash with the frozen baseline before any future experiment admission.
    """
    hf = importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
    if strict_hf and importlib.metadata.version("transformers") != HF_VERSION:
        raise ValueError("only the reviewed HF5.20.2 interface is admitted")
    layers = backbone.language_model.layers
    if set(calibrators) != {str(index) for index in LAYERS} or len(layers) != 32:
        raise ValueError("prototype requires exactly native layers15/27 of the 32-layer model")
    selected = {index: calibrators[str(index)] for index in LAYERS}
    for index, adapter in selected.items():
        attention = layers[index].self_attn
        if (attention.config._attn_implementation != "sdpa"
                or attention.attention_dropout != 0 or attention.is_causal is not True
                or attention.head_dim != adapter.head_dim
                or attention.config.num_attention_heads != adapter.heads):
            raise ValueError("native full-attention backend, dimensions or dropout differ")
        if strict_hf and (type(attention) is not hf.Qwen3_5Attention
                          or getattr(attention.forward, "__func__", None) is not hf.Qwen3_5Attention.forward):
            raise ValueError("the selected native attention already has an unreviewed implementation")
    modules = [*layers, *(layers[index].self_attn for index in LAYERS)]
    if any(getattr(module, "_trace_calibration_owner", None) is not None for module in modules):
        raise ValueError("a calibrator already owns these native instances")
    owner, methods = id(calibrators), []
    try:
        for index, layer in enumerate(layers):
            original = layer.forward
            active = index in selected

            def decoder_forward(_layer, *args, calibration_context=None, _original=original,
                                _active=active, **kwargs):
                if _active and calibration_context is not None:
                    kwargs["calibration_context"] = calibration_context
                return _original(*args, **kwargs)

            methods.append((layer, original))
            layer.forward = MethodType(decoder_forward, layer)
            layer._trace_calibration_owner = owner
        for index, adapter in selected.items():
            attention = layers[index].self_attn
            original = attention.forward

            def attention_forward(module, hidden_states, position_embeddings, attention_mask=None,
                                  past_key_values=None, calibration_context=None,
                                  _original=original, _adapter=adapter, **kwargs):
                if calibration_context is None:
                    return _original(hidden_states, position_embeddings, attention_mask,
                                     past_key_values=past_key_values, **kwargs)
                if kwargs.get("position_bias") is not None or kwargs.get("output_attentions", False):
                    raise ValueError("unreviewed position bias or attention-output capture")
                if past_key_values is not None and (type(past_key_values).__name__ != "DynamicCache"
                                                    or getattr(past_key_values, "is_compileable", False)):
                    raise ValueError("only native append-only DynamicCache is admitted")
                shape = hidden_states.shape[:-1]
                view = (*shape, -1, module.head_dim)
                q, gate = torch.chunk(module.q_proj(hidden_states).view(*shape, -1, module.head_dim * 2), 2, -1)
                gate = gate.reshape(*shape, -1)
                q0 = module.q_norm(q.reshape(view)).transpose(1, 2)
                k = module.k_norm(module.k_proj(hidden_states).view(view)).transpose(1, 2)
                v = module.v_proj(hidden_states).view(view).transpose(1, 2)
                q, k = hf.apply_rotary_pos_emb(q0, k, *position_embeddings)
                if past_key_values is not None:
                    k, v = past_key_values.update(k, v, module.layer_idx)
                if attention_mask is None and q.shape[2] > 1 and k.shape[2] != q.shape[2]:
                    raise ValueError("cached multi-token tail requires an explicit reviewed mask")
                interface = hf.ALL_ATTENTION_FUNCTIONS.get_interface(module.config._attn_implementation,
                                                                     hf.eager_attention_forward)
                output, weights = interface(module, q, k, v, attention_mask, dropout=0.,
                                             scaling=module.scaling, **kwargs)
                correction = _adapter(q0, q, k, v, calibration_context, attention_mask, module.scaling)
                output = (output + correction).reshape(*shape, -1).contiguous()
                output = module.o_proj(output * torch.sigmoid(gate))
                return output, weights

            methods.append((attention, original))
            attention.forward = MethodType(attention_forward, attention)
            attention._trace_calibration_owner = owner
    except (AttributeError, TypeError, ValueError):
        PatchHandle(owner, methods, {}).close()
        raise
    source = Path(inspect.getsourcefile(hf.Qwen3_5Attention))
    identity = {"transformers": importlib.metadata.version("transformers"),
                "native_attention_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "layers": list(LAYERS), "modes": {str(i): adapter.mode for i, adapter in selected.items()},
                "added_parameters": sum(parameter.numel() for adapter in selected.values() for parameter in adapter.parameters()),
                "context": "explicit immutable kwargs; no live QA state; one native cache update per attention call",
                "claim_boundary": "identity initialization and local FP32 reference partition conservation; not downstream perception or fused-kernel bitwise conservation"}
    return PatchHandle(owner, methods, identity)
