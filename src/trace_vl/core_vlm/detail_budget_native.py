"""Instance-local native packing for equal-budget spatial-compression controls.

No producer, backbone class, frozen module or visual-feature object is changed.
The original network remains the registered nn.Module: its parameter names and
all existing answer/forward methods are preserved. A handle restores its methods.
"""
from __future__ import annotations

import hashlib
import json
import weakref
from types import MethodType, SimpleNamespace

import torch

_MISSING = object()
POLICIES = ("grid4", "random", "residual")


def _need(value, message):
    if not value:
        raise ValueError(message)


def _default_pool(tokens, grid, **kwargs):
    # A caller consuming a frozen release can inject pool_fn and load this file
    # under an external package alias; no trace_vl import is required here.
    from .detail_budget import detail_budget_pool
    return detail_budget_pool(tokens, grid, **kwargs)


def _full_prefix_factory(net):
    for cls in type(net).__mro__:
        if cls.__name__ == "NativeVideoQALoss" and "prefix" in cls.__dict__:
            prefix = cls.__dict__["prefix"]
            packer = SimpleNamespace(bb=net.bb, mode="full", pool_grid=(4, 4), recent_dense_steps=0)
            return lambda steps, record: prefix(packer, steps, record)
    raise ValueError("Pass full_prefix_factory for a non-native or fake network")


def _step_identity(record, step, index, base_seed):
    layout = record["native_layout"]
    audit = layout.audit
    media = audit.get("video_sha256")
    _need(isinstance(media, str) and media, "Native media SHA is required for query-blind selection")
    indices = audit.get("frame_indices", [])
    _need(len(indices) == 2 * len(layout.frame_times), "Actual native frame indices must match the observed pairs")
    pair = indices[2 * index:2 * index + 2]
    _need(len(pair) == 2 and all(type(value) is int and value >= 0 for value in pair), "Two actual frame indices required")
    payload = {"policy": "detail-budget-query-blind-step-seed-v1", "base_seed": base_seed,
        "video_sha256": media, "frame_indices": pair, "frame_times": list(step.frame_times),
        "grid": list(step.grid), "frame_hw": audit.get("frame_hw")}
    raw = json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    key = hashlib.sha256(raw).hexdigest()
    return key, int(key[:16], 16) % (2**63 - 1)


def _attached_prefix(net, steps, record):
    return net._trace_detail_budget_attachment.prefix(steps, record)


def _attached_architecture(net):
    handle = net._trace_detail_budget_attachment
    original = handle._original_architecture
    value = dict(original()) if original is not None else {}
    value.update(spatial_compression_policy=handle.policy, historical_token_budget_per_block=16,
        coverage_anchor_tokens=16 if handle.policy == "grid4" else 4,
        native_detail_tokens=0 if handle.policy == "grid4" else 12,
        detail_grid4_cell_limit=0 if handle.policy == "grid4" else 1,
        recent_dense_steps=handle.recent_dense_steps, original_native_MRoPE_indices=True,
        question_conditioned_selection=False, extra_compressor_parameters=0,
        trained_compressor_claim=False, constant_memory_streaming_claim=False)
    return value


class DetailBudgetAttachment:
    """Proxy plus reversible ownership of ONE network instance's prefix method.

    ``handle.net`` is the unchanged nn.Module for DDP/optimizers. The handle may
    also be passed directly to explicit history/full-policy helpers: bb, EOS and
    other attributes delegate to that same network. This does not change its
    default generation policy; callers explicitly choose their generation API.
    """

    def __init__(self, net, *, policy="residual", pool_fn=None, base_seed=17,
                 recent_dense_steps=2, full_prefix_factory=None):
        _need(policy in POLICIES, "Policy must be grid4, random or residual")
        _need(type(base_seed) is int and 0 <= base_seed < 2**63, "A bounded integer base seed is required")
        _need(type(recent_dense_steps) is int and recent_dense_steps == 2, "These controls retain exactly two native recent blocks")
        _need(getattr(net, "mode", None) == "grid" and tuple(net.pool_grid) == (4, 4)
             and net.recent_dense_steps == recent_dense_steps
             and getattr(net, "native_prefix", "all") == "all", "An original all-prefix grid4/recent2 network is required")
        _need(not hasattr(net, "temporal") and not hasattr(net, "side_adapters"), "Do not mix another compressor or reader into these controls")
        _need(not hasattr(net, "_trace_detail_budget_attachment"), "This network already has a detail-budget owner")
        self._net_ref = weakref.ref(net)
        self.policy, self.base_seed, self.recent_dense_steps = policy, base_seed, recent_dense_steps
        self.pool_fn = pool_fn if pool_fn is not None else _default_pool
        self._full_prefix = full_prefix_factory if full_prefix_factory is not None else _full_prefix_factory(net)
        self._original_prefix = net.prefix
        self._saved_prefix = net.__dict__.get("prefix", _MISSING)
        self._original_architecture = getattr(net, "architecture_config", None)
        self._saved_architecture = net.__dict__.get("architecture_config", _MISSING)
        self.last_audit = None
        self.closed = False
        net._trace_detail_budget_attachment = self
        net.prefix = MethodType(_attached_prefix, net)
        net.architecture_config = MethodType(_attached_architecture, net)

    @property
    def net(self):
        net = self._net_ref()
        if net is None:
            raise RuntimeError("The attached network no longer exists")
        return net

    def __getattr__(self, name):
        return getattr(self.net, name)

    def prefix(self, steps, record):
        _need(not self.closed, "The detail-budget attachment is closed")
        history = len(steps) - self.recent_dense_steps
        _need(history >= 0, "Not enough native blocks for the fixed recent window")
        # Exact baseline: no duplicate packing, dtype changes, new counter or
        # metadata edits. Existing inherited teacher/forward methods call here.
        if self.policy == "grid4" or history == 0:
            result = self._original_prefix(steps, record)
            self.last_audit = {"policy": self.policy, "historical_blocks": history,
                "recent_dense_steps": self.recent_dense_steps, "historical_tokens_per_block": 16,
                "query_blind": True, "baseline_or_no_history_exact": True, "selections": []}
            return result
        embeds, positions, counter, answer, original_info = self._full_prefix(steps, record)
        ids = record["native_layout"].inputs["input_ids"]
        _need(ids.ndim == 2 and ids.shape[0] == 1 and embeds.ndim == 3 and embeds.shape[0] == 1
             and embeds.shape[1] == ids.shape[1] and positions.shape == (3, embeds.shape[1]),
             "Full prefix must retain the original one-example native token layout")
        counts = [int(step.grid[0]) * int(step.grid[1]) for step in steps]
        visual = (ids[0] == self.net.bb.video_token).nonzero().flatten()
        _need(len(visual) == sum(counts), "Native visual placeholders differ from dense features")
        chunks = visual.split(counts)
        parts, coords, emitted, audits = [], [], [], []
        cursor = removed = 0
        for index, (step, indices) in enumerate(zip(steps, chunks, strict=True)):
            lo, hi = int(indices[0]), int(indices[-1]) + 1
            _need(hi - lo == counts[index], "Native visual spans must be contiguous")
            native = embeds[0, lo:hi]
            pos = positions[:, lo:hi]
            parts.append(embeds[:, cursor:lo])
            coords.append(positions[:, cursor:lo])
            if index < history:
                key, seed = _step_identity(record, step, index, self.base_seed)
                selection = self.pool_fn(native, step.grid, policy=self.policy, seed=seed)
                selected = selection.source_indices
                _need(selection.tokens.shape == (16, embeds.shape[-1]) and selected.shape == (16,)
                     and selected.dtype == torch.long and selected.device == native.device
                     and selection.tokens.dtype == native.dtype and selection.tokens.device == native.device,
                     "The compressor must emit sixteen tokens and original-grid integer indices")
                _need(bool(((selected >= 0) & (selected < counts[index])).all())
                     and bool((selected[1:] > selected[:-1]).all())
                     and torch.equal(selection.rows * int(step.grid[1]) + selection.cols, selected),
                     "Detail indices must be unique original-grid raster positions")
                parts.append(selection.tokens[None])
                coords.append(pos[:, selected])
                emitted.append(16)
                removed += counts[index] - 16
                audits.append({"step": index, "media_step_sha256": key, "seed": seed,
                    "native_grid": list(step.grid), "source_indices": selected.detach().cpu().tolist(),
                    "is_detail": selection.is_detail.detach().cpu().tolist(),
                    "native_identity_fallback": counts[index] == 16})
            else:
                parts.append(embeds[:, lo:hi])
                coords.append(pos)
                emitted.append(counts[index])
            cursor = hi
        parts.append(embeds[:, cursor:])
        coords.append(positions[:, cursor:])
        _need(cursor < ids.shape[1] and int(ids[0, cursor]) == self.net.bb.vision_end,
             "The final native visual span must end at vision_end")
        boundary = cursor + 1 - removed
        result_embeds, result_positions = torch.cat(parts, 1), torch.cat(coords, 1)
        expected_length = embeds.shape[1] - sum(counts[:history]) + history * 16
        _need(result_embeds.shape[1] == expected_length == result_positions.shape[1], "The fixed history-token budget changed")
        audit = {"policy": self.policy, "historical_blocks": history,
            "historical_tokens_per_block": 16, "recent_dense_steps": self.recent_dense_steps,
            "query_blind": True, "original_native_MRoPE_indices": True,
            "text_and_recent_native_tokens_unchanged": True, "counter_object_unchanged": True,
            "baseline_or_no_history_exact": False, "selections": audits}
        info = {**original_info, "mode": "grid", "visual_tokens_per_step": emitted,
            "visual_tokens_total": sum(emitted), "recent_dense_steps": self.recent_dense_steps,
            "historical_pooled_steps": history, "historical_visual_tokens": history * 16,
            "dense_visual_tokens": sum(counts[history:]), "native_visual_end_boundary": boundary,
            "native_prefix": "all", "observed_blocks": len(steps), "observed_frame_count": 2 * len(steps),
            "prefix_frame_count": 2 * len(steps), "observed_dense_visual_tokens": sum(counts),
            "observed_frame_times": [time for step in steps for time in step.frame_times],
            "lm_prefix_frame_times": original_info.get("frame_times"),
            "lm_prefix_step_ends": original_info.get("step_ends"),
            "source_native_input_ids_sha256": record["native_layout"].audit.get("input_ids_sha256"),
            "side_readers": False, "carried_lm_state": False, "detail_budget": audit}
        self.last_audit = audit
        return result_embeds, result_positions, counter, answer, info

    def close(self):
        if self.closed:
            return
        net = self.net
        _need(getattr(net, "_trace_detail_budget_attachment", None) is self,
             "A different owner replaced the network's detail-budget attachment")
        _need(getattr(net.prefix, "__func__", None) is _attached_prefix,
             "Another caller replaced the attached prefix; refusing to overwrite it")
        _need(getattr(net.architecture_config, "__func__", None) is _attached_architecture,
             "Another caller replaced the architecture descriptor; refusing to overwrite it")
        for name, saved in (("prefix", self._saved_prefix), ("architecture_config", self._saved_architecture)):
            if saved is _MISSING:
                delattr(net, name)
            else:
                setattr(net, name, saved)
        delattr(net, "_trace_detail_budget_attachment")
        # Bound original methods/full factories can otherwise retain an entire
        # GPU model after callers close one arm and load the next.
        self._original_prefix = self._original_architecture = self._full_prefix = None
        self._saved_prefix = self._saved_architecture = self.pool_fn = None
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def attach_detail_budget(net, *, policy="residual", pool_fn=None, base_seed=17,
                         recent_dense_steps=2, full_prefix_factory=None):
    """Attach a fixed policy locally; return a handle whose ``net`` is original."""
    return DetailBudgetAttachment(net, policy=policy, pool_fn=pool_fn, base_seed=base_seed,
        recent_dense_steps=recent_dense_steps, full_prefix_factory=full_prefix_factory)
