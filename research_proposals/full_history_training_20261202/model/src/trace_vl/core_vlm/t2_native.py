"""Native recent vision plus an explicit, query-read visual side bank.

Decoder forward arguments carry immutable per-call memory through non-reentrant
checkpoint recomputation. No forward hook, process-global context or live bank
is installed. Native pretrained module/LoRA parameter paths are unchanged.
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from pathlib import Path
from types import MethodType, SimpleNamespace

import torch
from torch import nn

from .native import NativeLayout, NativeVideoQALoss
from .native_generate import greedy_from_cache
from .qa import grid_pool, validate_steps


@dataclass(frozen=True)
class SideMemoryContext:
    banks: tuple[torch.Tensor, ...]
    times: tuple[torch.Tensor, ...]
    cutoffs: tuple[float, ...]
    active: torch.Tensor  # [B,L], only answer-prediction positions


def choose_adapter_layers(backbone):
    """For the actual 32-layer 4B model: full-attention layers 15 and 27."""
    kinds = list(backbone.model.config.text_config.layer_types)
    full = [i for i, kind in enumerate(kinds) if kind == "full_attention"]
    if len(full) < 2:
        raise ValueError("T2 requires at least two native full-attention layers")
    first = full[max(0, len(full) // 2 - 1)]
    second = full[-2] if len(full) > 2 else full[-1]
    if first == second:
        second = full[-1]
    return first, second


def _timestamp_suffix(backbone, ids, stop, seconds):
    """Match existing one-decimal display tokens without reformatting the input.

    Processor arithmetic and its audit can land on opposite IEEE half-rounding
    sides. Admit either adjacent display only within the 0.050001-second display
    quantization tolerance. This never changes physical frame PTS/query bounds.
    """
    seconds = float(seconds)
    if not math.isfinite(seconds) or seconds < 0 or not math.isfinite(seconds * 10):
        raise ValueError("unrecognized native timestamp/vision wrapper")
    displays = dict.fromkeys((f"{seconds:.1f}", f"{math.floor(seconds * 10) / 10:.1f}",
                              f"{math.ceil(seconds * 10) / 10:.1f}"))
    matches = []
    for display in displays:
        if abs(float(display) - seconds) > .050001:
            continue
        tokens = backbone.ids(f"<{display} seconds>")
        start = stop - len(tokens)
        if 0 < len(tokens) <= 64 and start >= 0 and ids[start:stop].tolist() == tokens:
            matches.append((start, float(display)))
    if len(matches) != 1:
        raise ValueError("unrecognized native timestamp/vision wrapper")
    return matches[0]


def recent_native_record(backbone, steps, record, recent_dense_steps=2):
    """Remove complete old timestamp/vision wrappers, then repack native RoPE.

    No image is decoded, re-encoded or resized. Timestamp spans are validated
    against the processor audit before slicing; unknown layouts fail closed.
    A caller may already have supplied the exact recent-only native layout.
    """
    if type(recent_dense_steps) is not int or not 1 <= recent_dense_steps <= len(steps):
        raise ValueError("recent dense blocks must fit the observed prefix")
    layout = record["native_layout"]
    recent = steps[-recent_dense_steps:]
    if layout.frame_times == [list(step.frame_times) for step in recent]:
        return recent, record
    if layout.frame_times != [list(step.frame_times) for step in steps]:
        raise ValueError("native layout differs from the complete observed prefix")
    inputs = layout.inputs
    ids = inputs["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError("T2 native packing requires one unpadded example")
    visual = (ids[0] == backbone.video_token).nonzero().flatten()
    counts = [step.grid[0] * step.grid[1] for step in steps]
    if len(visual) != sum(counts):
        raise ValueError("native visual span count differs from observed steps")
    chunks = visual.split(counts)
    timestamp_text = layout.audit.get("timestamp_text_seconds")
    if timestamp_text is None or len(timestamp_text) != len(steps):
        raise ValueError("T2 wrapper slicing requires audited native timestamp text")
    spans, displayed = [], []
    for indices, seconds in zip(chunks, timestamp_text, strict=True):
        lo, hi = int(indices[0]), int(indices[-1]) + 1
        if (hi - lo != len(indices) or lo < 1 or hi >= ids.shape[1]
                or int(ids[0, lo - 1]) != backbone.vision_start
                or int(ids[0, hi]) != backbone.vision_end):
            raise ValueError("unrecognized native timestamp/vision wrapper")
        start, display = _timestamp_suffix(backbone, ids[0], lo - 1, seconds)
        if spans and start != spans[-1][1]:
            raise ValueError("unrecognized native timestamp/vision wrapper sequence")
        spans.append((start, hi + 1))
        displayed.append(display)
    keep = torch.ones(ids.shape[1], dtype=torch.bool, device=ids.device)
    for start, end in spans[:-recent_dense_steps]:
        keep[start:end] = False
    sliced = {}
    for name in ("input_ids", "attention_mask", "mm_token_type_ids"):
        value = inputs[name]
        if value.shape != ids.shape:
            raise ValueError("native token metadata must match input IDs")
        sliced[name] = value[:, keep.to(value.device)]
    grid = inputs["video_grid_thw"].clone()
    if grid.shape != (1, 3) or int(grid[0, 0]) != len(steps):
        raise ValueError("T2 requires one complete native video grid")
    grid[0, 0] = recent_dense_steps
    sliced["video_grid_thw"] = grid
    audit = {**layout.audit,
             "input_ids_sha256": hashlib.sha256(sliced["input_ids"].cpu().numpy().tobytes()).hexdigest(),
             "timestamp_text_seconds": list(timestamp_text[-recent_dense_steps:]),
             "t2_timestamp_display_seconds": displayed[-recent_dense_steps:],
             "t2_timestamp_display_tolerance_seconds": .050001,
             "t2_removed_historical_wrappers": len(steps) - recent_dense_steps}
    recent_layout = NativeLayout(sliced, [list(step.frame_times) for step in recent],
                                 layout.question, audit)
    return recent, {**record, "native_layout": recent_layout}


def _add_memory(hidden, adapter, context):
    if context is None:
        return hidden
    if (hidden.ndim != 3 or context.active.shape != hidden.shape[:2]
            or len(context.banks) != hidden.shape[0]):
        raise ValueError("side memory/query mask does not match decoder states")
    updates = []
    for batch in range(hidden.shape[0]):
        indices = context.active[batch].nonzero().flatten()
        delta = adapter(hidden[batch, indices], context.banks[batch],
                        context.times[batch], context.cutoffs[batch])
        updates.append(torch.zeros_like(hidden[batch]).index_copy(0, indices, delta))
    return hidden + torch.stack(updates)


class T2NativeVideoQALoss(NativeVideoQALoss):
    """Train real LM LoRA and two side readers from answer-token QA loss.

    History is question-blind reservoir-selected, pooled 4x4 and kept outside
    the LM prefix. Recent two blocks remain dense in the native prefix and are
    also pooled as relation candidates. The first version uses fresh LM prefill
    for every question; it makes no carried-GDN-state claim.
    """

    def __init__(self, backbone, *, side_mode="pair", width=256, history_blocks=64,
                 recent_dense_steps=2, pool_grid=(4, 4), writer_seed=17,
                 adapter_layers=None, answer_end_token_id=None):
        super().__init__(backbone, mode="full", pool_grid=pool_grid,
                         answer_end_token_id=answer_end_token_id)
        from .temporal_relation import TemporalRelationAdapter

        if (type(history_blocks) is not int or not 1 <= history_blocks <= 64
                or type(recent_dense_steps) is not int or recent_dense_steps != 2
                or type(writer_seed) is not int):
            raise ValueError("T2 requires up to 64 history blocks and exactly two dense recent blocks")
        self.history_blocks, self.recent_dense_steps = history_blocks, recent_dense_steps
        self.writer_seed, self.side_mode, self.width = writer_seed, side_mode, width
        self.adapter_layers = tuple(choose_adapter_layers(backbone) if adapter_layers is None else adapter_layers)
        kinds = list(backbone.model.config.text_config.layer_types)
        if (len(self.adapter_layers) != 2 or len(set(self.adapter_layers)) != 2
                or any(type(i) is not int or not 0 <= i < len(kinds)
                       or kinds[i] != "full_attention" for i in self.adapter_layers)):
            raise ValueError("T2 requires two distinct native full-attention insertion layers")
        self.side_adapters = nn.ModuleDict({str(i): TemporalRelationAdapter(
            backbone.hidden, width=width, mode=side_mode,
            max_blocks=history_blocks + recent_dense_steps).to(backbone.device)
            for i in self.adapter_layers})
        self.side_enabled = True
        self._patched = []
        for index, layer in enumerate(backbone.language_model.layers):
            if getattr(layer, "_trace_t2_owner", None) is not None:
                self.close()
                raise ValueError("this backbone already has a T2 reader owner")
            original = layer.forward
            adapter = self.side_adapters[str(index)] if index in self.adapter_layers else None

            def forward(_layer, hidden_states, *args, t2_context=None,
                        _original=original, _adapter=adapter, **kwargs):
                result = _original(hidden_states, *args, **kwargs)
                if _adapter is None or t2_context is None:
                    return result
                if isinstance(result, tuple):
                    return (_add_memory(result[0], _adapter, t2_context), *result[1:])
                return _add_memory(result, _adapter, t2_context)

            layer.forward = MethodType(forward, layer)
            layer._trace_t2_owner = id(self)
            self._patched.append((layer, original))

    def close(self):
        """Release this net's method wrappers without altering any parameters."""
        for layer, original in self._patched:
            if getattr(layer, "_trace_t2_owner", None) == id(self):
                layer.forward = original
                del layer._trace_t2_owner
        self._patched.clear()

    def architecture_config(self):
        return {"architecture": "t2-native-side-relation-v1", "side_mode": self.side_mode,
                "width": self.width, "adapter_layers": list(self.adapter_layers),
                "history_blocks": self.history_blocks, "recent_dense_steps": self.recent_dense_steps,
                "pool_grid": list(self.pool_grid), "writer_seed": self.writer_seed,
                "bank_time": "actual-frame-midpoint", "writer": "source-seeded-reservoir",
                "lm_prefix": "native-recent-only", "carried_lm_state": False}

    def side_adapter_state(self):
        return {"config": self.architecture_config(), "state_dict": {
            name: value.detach().cpu().clone() for name, value in self.side_adapters.state_dict().items()}}

    def save_side_adapters(self, path):
        path = Path(path)
        temporary = path.with_name(path.name + ".tmp")
        torch.save(self.side_adapter_state(), temporary)
        temporary.replace(path)

    def load_side_adapters(self, path):
        state = torch.load(path, map_location=self.bb.device, weights_only=True)
        if state.get("config") != self.architecture_config():
            raise ValueError("T2 adapter architecture identity differs")
        self.side_adapters.load_state_dict(state["state_dict"], strict=True)

    def memory_bank(self, steps, record):
        validate_steps(steps, record["query_time"], self.bb.hidden)
        if len(steps) < self.recent_dense_steps:
            raise ValueError("T2 requires two observed recent blocks")
        history = len(steps) - self.recent_dense_steps
        selected = list(range(min(history, self.history_blocks)))
        source = str(record.get("source_group", record.get("video", "unlabelled-source")))
        seed = int.from_bytes(hashlib.sha256(f"{self.writer_seed}:{source}".encode()).digest()[:8], "big")
        rng = random.Random(seed)
        for index in range(self.history_blocks, history):
            slot = rng.randrange(index + 1)
            if slot < self.history_blocks:
                selected[slot] = index
        selected.sort()
        selected.extend(range(history, len(steps)))
        values = torch.stack([grid_pool(steps[i].tokens.to(self.bb.device, self.bb.dtype),
                                       steps[i].grid, self.pool_grid)[0] for i in selected])
        times = torch.tensor([sum(steps[i].frame_times) / 2 for i in selected],
                             device=self.bb.device, dtype=torch.float64)
        if not bool(torch.isfinite(times).all()) or bool((times[1:] <= times[:-1]).any()):
            raise ValueError("bank midpoint timestamps must be finite and strictly chronological")
        return values, times, selected

    def _pack(self, steps, record):
        bank, times, selected = self.memory_bank(steps, record)
        recent, recent_record = recent_native_record(self.bb, steps, record, self.recent_dense_steps)
        # Reuse native packing with an immutable full-mode view. No mutable net
        # flag is changed between overlapping forwards or checkpoint replays.
        packer = SimpleNamespace(bb=self.bb, mode="full", pool_grid=self.pool_grid,
                                 recent_dense_steps=0)
        packed = NativeVideoQALoss.prefix(packer, recent, recent_record)
        embeds, positions, counter, answer, info = packed
        info = {**info, "protocol": "t2-native-side-relation-v1",
                "recent_dense_steps": self.recent_dense_steps, "dense_visual_tokens": info["visual_tokens_total"],
                "historical_visual_tokens": 0, "bank_selected_step_indices": selected,
                "bank_block_midpoints": times.tolist(), "bank_blocks": len(selected),
                "bank_historical_blocks": len(selected) - self.recent_dense_steps,
                "bank_visual_tokens": bank.shape[0] * bank.shape[1],
                "bank_value_bytes": bank.numel() * bank.element_size(),
                "lm_prefix_frame_times": info["frame_times"],
                "lm_prefix_step_ends": info["step_ends"],
                "frame_times": [t for step in steps for t in step.frame_times],
                "step_ends": [step.end for step in steps],
                "observed_blocks": len(steps), "insertion_layers": list(self.adapter_layers),
                "carried_lm_state": False}
        return (embeds, positions, counter, answer, info), bank, times, recent_record

    def prefix(self, steps, record):
        return self._pack(steps, record)[0]

    def _lm(self, embeds, positions, context, *, cache=None, use_cache=False, attention_mask=None):
        if positions.ndim == 2:
            positions = positions[:, None]
        if positions.shape != (3, embeds.shape[0], embeds.shape[1]):
            raise ValueError("native positions do not match T2 LM input")
        result = self.bb.language_model(inputs_embeds=embeds, position_ids=positions,
            past_key_values=cache, use_cache=use_cache, attention_mask=attention_mask,
            t2_context=context if self.side_enabled else None)
        return result.last_hidden_state

    def answer_logits(self, steps, record):
        packed, bank, times, _ = self._pack(steps, record)
        embeds, positions, counter, answer, info = packed
        target = self.bb.ids(answer)
        if self.answer_end_token_id is not None:
            target += [self.answer_end_token_id]
        if not target:
            raise ValueError("tokenizer produced an empty answer")
        start = embeds.shape[1] - 1
        if len(target) > 1:
            embeds = torch.cat([embeds, self.bb.embed_ids(target[:-1])], 1)
            positions = torch.cat([positions, counter.text(len(target) - 1, self.bb.device)], 1)
        active = torch.arange(embeds.shape[1], device=embeds.device)[None] >= start
        context = SideMemoryContext((bank,), (times,), (float(record["query_time"]),), active)
        hidden = self._lm(embeds, positions, context, use_cache=False)
        logits = self.bb.logits(hidden[:, start:]).float()
        targets = torch.tensor(target, dtype=torch.long, device=logits.device)
        return logits, targets, {**info, "answer_tokens": len(target), "sequence_tokens": embeds.shape[1]}

    def answer_logits_batch(self, steps, records):
        if not records or len(steps) != len(records):
            raise ValueError("nonempty matching T2 batches required")
        values = [self.answer_logits(s, row) for s, row in zip(steps, records, strict=True)]
        return tuple([value[i] for value in values] for i in range(3))

    def forward_features(self, steps, record, **kwargs):
        return self.forward(steps, record, **kwargs)

    @torch.no_grad()
    def generate_native(self, steps, record, *, max_new_tokens=16, eos_ids=None,
                        return_first_logits=False):
        packed, bank, times, recent_record = self._pack(steps, record)
        embeds, positions, counter, _, _ = packed
        if embeds.shape[1] < 2 or not bool((positions[:, -1] == positions[0, -1]).all()):
            raise ValueError("native generation must end at one text-coordinate position")
        if int(positions[0, -1]) + 1 != counter.pos:
            raise ValueError("native final text position differs from the continuation counter")
        cache = self.bb.new_cache()
        inactive = torch.zeros((1, embeds.shape[1] - 1), dtype=torch.bool, device=embeds.device)
        context = SideMemoryContext((bank,), (times,), (float(record["query_time"]),), inactive)
        self._lm(embeds[:, :-1], positions[:, :-1], context, cache=cache, use_cache=True)
        view = _GenerationView(self, bank, times, float(record["query_time"]))
        tail = [int(recent_record["native_layout"].inputs["input_ids"][0, -1])]
        return greedy_from_cache(view, cache, int(positions[0, -1]), tail,
            max_new_tokens=max_new_tokens, eos_ids=eos_ids, return_first_logits=return_first_logits)

    @torch.no_grad()
    def generate(self, steps, record, max_new_tokens=16, *, return_choice=False):
        result, logits = self.generate_native(steps, record, max_new_tokens=max_new_tokens,
            eos_ids=self.answer_end_token_id, return_first_logits=True)
        if not return_choice:
            return result["token_ids"]
        choices = [self.bb.ids(chr(65 + i)) for i in range(len(record["options"]))]
        if any(len(ids) != 1 for ids in choices):
            raise ValueError("first-token MC control requires single-token option letters")
        return result["token_ids"], int(logits[[ids[0] for ids in choices]].argmax())


class _GenerationView:
    def __init__(self, net, bank, times, cutoff):
        self.net, self.bank, self.times, self.cutoff = net, bank, times, cutoff
        self.model, self.tokenizer, self.device = net.bb.model, net.bb.tokenizer, net.bb.device

    def embed_ids(self, ids):
        return self.net.bb.embed_ids(ids)

    def logits(self, hidden):
        return self.net.bb.logits(hidden)

    def lm(self, embeds, positions, cache):
        active = torch.ones(embeds.shape[:2], dtype=torch.bool, device=embeds.device)
        context = SideMemoryContext((self.bank,), (self.times,), (self.cutoff,), active)
        return self.net._lm(embeds, positions, context, cache=cache, use_cache=True)
