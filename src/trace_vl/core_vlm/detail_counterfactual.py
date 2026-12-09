"""Full-native teacher prefixes with explicit old-region removal interventions.

This module does not compute utility labels or inspect gold answers. A caller
uses the same frozen teacher and observed frames to measure the SIGNED target
NLL(region removed) - NLL(full native reference). Removal is an intervention,
not an identified semantic evidence mask or a learned hard-selection gradient.
"""
from __future__ import annotations

import hashlib
import json
from types import MethodType, SimpleNamespace
import weakref

import torch

_MISSING = object()


def _need(value, message):
    if not value:
        raise ValueError(message)


def _full_prefix_factory(net):
    # Work with the ALREADY loaded frozen class rather than importing a second
    # producer or requiring identity with its VisualStep/NativeLayout types.
    for cls in type(net).__mro__:
        if cls.__name__ == "NativeVideoQALoss" and "prefix" in cls.__dict__:
            prefix = cls.__dict__["prefix"]
            packer = SimpleNamespace(bb=net.bb, mode="full", pool_grid=(4, 4), recent_dense_steps=0)
            return lambda steps, record: prefix(packer, steps, record)
    raise ValueError("Pass full_prefix_factory for a fake or non-native teacher")


def _attached_prefix(net, steps, record):
    return net._trace_region_ablation_attachment.prefix(steps, record)


def _attached_architecture(net):
    handle = net._trace_region_ablation_attachment
    original = handle._original_architecture
    value = dict(original()) if original is not None else {}
    value.update(teacher_visual_reference="full-native", spatial_region_ablation={
        "old_step_indices": list(handle.old_step_indices), "region_index": handle.region_index,
        "region_grid": list(handle.region_grid), "protected_recent_steps": handle.recent_dense_steps},
        ablation_definition_question_conditioned=False, ablation_definition_gold_conditioned=False,
        original_native_MRoPE_indices=True, added_counterfactual_parameters=0,
        counterfactual_label_learning_claim=False, constant_memory_streaming_claim=False)
    return value


class RegionAblationAttachment:
    """Reversible, instance-local prefix attachment to the original nn.Module.

    region_index is a flat row-major region ID. None means the complete native
    reference, not the original network's potentially grid-compressed prefix.
    For one-region labels, pass exactly one old step. Multiple old steps measure
    the joint intervention and are not separate per-step labels.

    Existing answer/forward methods use the attached prefix. For cached teacher
    helpers call history_answer_logits/generate_history_answer with policy=full;
    this attachment intentionally does not change the network's default decoder.
    """

    def __init__(self, net, old_step_indices=(), region_index=None, *, region_grid=(4, 4),
                 recent_dense_steps=2, full_prefix_factory=None):
        if old_step_indices is None:
            old_step_indices = ()
        elif type(old_step_indices) is int:
            old_step_indices = (old_step_indices,)
        _need(isinstance(old_step_indices, (tuple, list))
             and all(type(index) is int and index >= 0 for index in old_step_indices)
             and len(old_step_indices) == len(set(old_step_indices)), "Unique nonnegative old-step indices are required")
        _need(isinstance(region_grid, (tuple, list)) and len(region_grid) == 2
             and all(type(value) is int and value > 0 for value in region_grid), "Positive integer region rows and columns required")
        cells = region_grid[0] * region_grid[1]
        _need(region_index is None or (type(region_index) is int and 0 <= region_index < cells),
             "region_index must be None or a valid flat row-major region ID")
        _need(region_index is None or (old_step_indices and cells > 1),
             "Region removal requires target old steps and must retain visual tokens in each block")
        _need(type(recent_dense_steps) is int and recent_dense_steps == 2, "This teacher intervention protects exactly two recent blocks")
        _need(getattr(net, "native_prefix", "all") == "all", "An all-prefix native teacher is required")
        _need(not hasattr(net, "temporal") and not hasattr(net, "side_adapters"), "Do not mix another compressor or side reader into the teacher")
        _need(not hasattr(net, "_trace_region_ablation_attachment")
             and not hasattr(net, "_trace_detail_budget_attachment"), "The teacher already has a prefix-intervention owner")
        self._net_ref = weakref.ref(net)
        self.old_step_indices = tuple(sorted(old_step_indices))
        self.region_grid, self.region_index = tuple(region_grid), region_index
        self.recent_dense_steps = recent_dense_steps
        self._original_prefix = net.prefix
        self._saved_prefix = net.__dict__.get("prefix", _MISSING)
        self._original_architecture = getattr(net, "architecture_config", None)
        self._saved_architecture = net.__dict__.get("architecture_config", _MISSING)
        self._full_prefix = full_prefix_factory if full_prefix_factory is not None else _full_prefix_factory(net)
        self.last_audit = None
        self.closed = False
        net._trace_region_ablation_attachment = self
        net.prefix = MethodType(_attached_prefix, net)
        net.architecture_config = MethodType(_attached_architecture, net)

    @property
    def net(self):
        net = self._net_ref()
        if net is None:
            raise RuntimeError("The attached teacher no longer exists")
        return net

    def __getattr__(self, name):
        return getattr(self.net, name)

    def prefix(self, steps, record):
        _need(not self.closed, "The region-ablation attachment is closed")
        history = len(steps) - self.recent_dense_steps
        _need(history >= 0 and all(index < history for index in self.old_step_indices),
             "Ablation targets must be old steps; the recent two blocks cannot be changed")
        embeds, positions, counter, answer, full_info = self._full_prefix(steps, record)
        ids = record["native_layout"].inputs["input_ids"]
        _need(ids.ndim == 2 and ids.shape[0] == 1 and embeds.ndim == 3 and embeds.shape[0] == 1
             and embeds.shape[1] == ids.shape[1] and positions.shape == (3, embeds.shape[1]),
             "Full-native reference must preserve the original unpadded native layout")
        counts = [int(step.grid[0]) * int(step.grid[1]) for step in steps]
        visual = (ids[0] == self.net.bb.video_token).nonzero().flatten()
        _need(len(visual) == sum(counts) and len(visual) > 0, "Dense native features and visual placeholders differ")
        chunks = visual.split(counts)
        keep = torch.ones(embeds.shape[1], dtype=torch.bool, device=embeds.device)
        emitted, removed_global, interventions = list(counts), [], []
        rows, cols = self.region_grid
        target_steps = set(self.old_step_indices)
        for index, (step, indices) in enumerate(zip(steps, chunks, strict=True)):
            lo, hi = int(indices[0]), int(indices[-1]) + 1
            _need(hi - lo == counts[index], "Native visual spans must be contiguous")
            if self.region_index is None or index not in target_steps:
                continue
            h, w = step.grid
            _need(type(h) is int and type(w) is int and h >= rows and w >= cols,
                 "The region grid must fit the targeted native visual grid")
            rr, cc = divmod(self.region_index, cols)
            r0, r1 = rr * h // rows, (rr + 1) * h // rows
            c0, c1 = cc * w // cols, (cc + 1) * w // cols
            native = (torch.arange(r0, r1, device=embeds.device)[:, None] * w
                      + torch.arange(c0, c1, device=embeds.device)[None, :]).flatten()
            _need(0 < len(native) < counts[index], "Each intervention must remove a nonempty proper native region")
            absolute = native + lo
            keep[absolute] = False
            emitted[index] -= len(native)
            absolute_list = absolute.detach().cpu().tolist()
            removed_global.extend(absolute_list)
            interventions.append({"step": index, "native_grid": [h, w], "region_index": self.region_index,
                "region_row": rr, "region_col": cc, "region_bounds": [r0, r1, c0, c1],
                "removed_local_native_indices": native.detach().cpu().tolist(),
                "removed_original_prefix_indices": absolute_list,
                "removed_native_MRoPE": positions[:, absolute].detach().cpu().tolist(),
                "removed_visual_tokens": len(native), "remaining_visual_tokens": emitted[index]})
        cursor = int(chunks[-1][-1]) + 1
        _need(cursor < ids.shape[1] and int(ids[0, cursor]) == self.net.bb.vision_end,
             "The final native visual span must end at vision_end")
        removed = len(removed_global)
        boundary = cursor + 1 - removed
        if removed:
            result_embeds, result_positions = embeds[:, keep], positions[:, keep]
        else:
            result_embeds, result_positions = embeds, positions
        _need(result_embeds.shape[1] == embeds.shape[1] - removed == result_positions.shape[1],
             "Counterfactual token counts differ from the recorded native removal")
        layout = record["native_layout"]
        observation = record.get("observation", {})
        definition = {"schema": "native-old-region-ablation-v1", "reference": "full-native",
            "old_step_indices": list(self.old_step_indices), "region_grid": list(self.region_grid),
            "region_index": self.region_index, "protected_recent_steps": self.recent_dense_steps,
            "media_sha256": layout.audit.get("video_sha256"), "frame_indices": layout.audit.get("frame_indices"),
            "frame_times": [list(step.frame_times) for step in steps],
            "native_grids": [list(step.grid) for step in steps], "frame_hw": layout.audit.get("frame_hw"),
            "query_time": record.get("query_time"),
            "observation": {key: observation.get(key) for key in ("start", "end")}}
        definition_sha = hashlib.sha256(json.dumps(definition, sort_keys=True, allow_nan=False).encode()).hexdigest()
        audit = {**definition, "definition_sha256": definition_sha,
            "full_native_reference": self.region_index is None,
            "full_prefix_tokens": embeds.shape[1], "result_prefix_tokens": result_embeds.shape[1],
            "original_native_visual_tokens_per_step": counts, "remaining_visual_tokens_per_step": emitted,
            "removed_visual_tokens": removed, "removed_original_prefix_indices": removed_global,
            "interventions": interventions, "original_native_MRoPE_indices": True,
            "text_and_recent_native_tokens_unchanged": True, "counter_object_unchanged": True,
            "ablation_definition_uses_question_or_gold": False,
            "signed_utility_definition": "NLL(region_removed)-NLL(full_native_reference)",
            "utility_computed_by_this_wrapper": False, "semantic_evidence_identified_claim": False}
        info = {**full_info, "mode": "full", "visual_tokens_per_step": emitted, "visual_tokens_total": sum(emitted),
            "historical_pooled_steps": 0, "dense_visual_tokens": sum(emitted),
            "historical_visual_tokens": sum(emitted[:history]), "native_visual_end_boundary": boundary,
            "native_prefix": "all", "observed_blocks": len(steps), "observed_frame_count": 2 * len(steps),
            "prefix_frame_count": 2 * len(steps), "observed_dense_visual_tokens": sum(counts),
            "observed_frame_times": [time for step in steps for time in step.frame_times],
            "lm_prefix_frame_times": full_info.get("frame_times"), "lm_prefix_step_ends": full_info.get("step_ends"),
            "source_native_input_ids_sha256": layout.audit.get("input_ids_sha256"),
            "region_ablation": audit, "side_readers": False, "carried_lm_state": False}
        self.last_audit = audit
        return result_embeds, result_positions, counter, answer, info

    def close(self):
        if self.closed:
            return
        net = self.net
        _need(getattr(net, "_trace_region_ablation_attachment", None) is self
             and getattr(net.prefix, "__func__", None) is _attached_prefix
             and getattr(net.architecture_config, "__func__", None) is _attached_architecture,
             "Another caller changed this teacher's prefix-intervention ownership")
        for name, saved in (("prefix", self._saved_prefix), ("architecture_config", self._saved_architecture)):
            if saved is _MISSING:
                delattr(net, name)
            else:
                setattr(net, name, saved)
        delattr(net, "_trace_region_ablation_attachment")
        self._original_prefix = self._original_architecture = self._full_prefix = None
        self._saved_prefix = self._saved_architecture = None
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def attach_region_ablation(net, old_step_indices=(), region_index=None, *, region_grid=(4, 4),
                           recent_dense_steps=2, full_prefix_factory=None):
    """Attach a full-native reference or specified old-region teacher ablation."""
    return RegionAblationAttachment(net, old_step_indices, region_index, region_grid=region_grid,
        recent_dense_steps=recent_dense_steps, full_prefix_factory=full_prefix_factory)
