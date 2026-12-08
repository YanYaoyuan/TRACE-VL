"""Direct historical-visual FA access intervention on disposable QA caches.

This is a checkpoint diagnostic, not a constant-memory streaming model. Both
policies prefill the same complete visual prefix. Historical text and indirect
history in native GDN states/recent KV remain. Each question gets a fresh cache.
The current frozen checkpoint loader remains responsible for its own arithmetic.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class HistoryKVPlan:
    policy: str
    boundary: int
    keep_indices: tuple[int, ...]
    dropped_visual_tokens: int
    historical_visual_spans: tuple[tuple[int, int], ...]
    recent_steps: int


@dataclass
class HistoryQACache:
    cache: object
    embeds: torch.Tensor
    positions: torch.Tensor
    counter: object
    answer: str
    metadata: dict
    plan: HistoryKVPlan
    audit: dict


def plan_history_kv(backbone, steps, record, metadata, prefix_tokens,
                    policy="drop_old_visual", recent_steps=2):
    """Map dense native placeholders to the actual post-pooling KV indices.

    Drop visual values only. Timestamp and delimiter retention is intentional;
    claiming a bounded total KV cache from this intervention would be incorrect.
    """
    if policy not in ("full", "drop_old_visual"):
        raise ValueError("explicit full/drop_old_visual policy required")
    if type(recent_steps) is not int or not 0 < recent_steps <= len(steps):
        raise ValueError("recent_steps must fit the observed visual blocks")
    ids = record["native_layout"].inputs["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError("one unpadded native QA is required")
    dense = [int(step.grid[0]) * int(step.grid[1]) for step in steps]
    emitted = metadata["visual_tokens_per_step"]
    if (len(emitted) != len(dense) or any(n <= 0 for n in dense)
            or any(type(n) is not int or not 0 < n <= d for n, d in zip(emitted, dense))):
        raise ValueError("actual pooled/native visual geometry differs")
    raw = (ids[0] == backbone.video_token).nonzero().flatten().tolist()
    if len(raw) != sum(dense):
        raise ValueError("native dense placeholders do not match the observed steps")
    removed = cursor = 0
    historical = []
    for i, (count, output) in enumerate(zip(dense, emitted, strict=True)):
        chunk = raw[cursor:cursor + count]
        if chunk[-1] - chunk[0] + 1 != count:
            raise ValueError("each native visual span must be contiguous")
        lo = chunk[0] - removed
        if i < len(steps) - recent_steps:
            historical.append((lo, lo + output))
        removed += count - output
        cursor += count
    raw_end = raw[-1] + 1
    if raw_end >= ids.shape[1] or int(ids[0, raw_end]) != backbone.vision_end:
        raise ValueError("final visual span must end at native vision_end")
    boundary = raw_end + 1 - removed
    if not 0 < boundary < prefix_tokens:
        raise ValueError("visual boundary must precede every question token")
    if metadata.get("native_visual_end_boundary", boundary) != boundary:
        raise ValueError("protected and KV intervention boundaries differ")
    drop = {j for lo, hi in historical for j in range(lo, hi)} if policy != "full" else set()
    if any(j < 0 or j >= boundary for j in drop):
        raise ValueError("historical visual span is outside the pre-question cache")
    keep = tuple(i for i in range(boundary) if i not in drop)
    return HistoryKVPlan(policy, boundary, keep, len(drop), tuple(historical), recent_steps)


def _linear_signature(cache, indices):
    """Observe pointer/version identities without copying large recurrent states."""
    def tensor(value):
        if value is None:
            return None
        try:
            version = value._version
        except RuntimeError:  # inference-mode tensors have no version counter
            version = None
        return (value.data_ptr(), version, tuple(value.shape), value.dtype)

    result = []
    for index in indices:
        layer = cache.layers[index]
        for name in ("recurrent_states", "conv_states"):
            values = getattr(layer, name, None)
            if isinstance(values, dict):
                result.extend((index, name, key, tensor(value)) for key, value in values.items())
            elif torch.is_tensor(values):
                result.append((index, name, tensor(values)))
    for index, state in getattr(cache, "_trace_protected_state_slots", {}).items():
        result.append((index, "protected", tensor(state.evidence), tensor(state.scratch),
                       state.processed_tokens, state.boundary))
    return tuple(result)


def _kv_bytes(bb, cache):
    return sum(value.numel() * value.element_size() for index in bb.full_layers
               for value in (cache.layers[index].keys, cache.layers[index].values)
               if value is not None)


def _context_factory(factory):
    if factory is None:
        # A frozen compatibility loader supplies this existing type at runtime.
        # No copied model source tree is needed for the new intervention.
        from trace_vl.core_vlm.protected_state_torchops import ProtectedStateContext
        return ProtectedStateContext
    return factory


def prepare_history_cache(net, steps, record, policy="drop_old_visual", *,
                          recent_steps=2, context_factory=None):
    """Prefill through vision_end, then prune BEFORE processing any question.

    Full and pruned controls use identical prefix chunking. For gradient-carrying
    use, callers must enable functional native linear-cache updates as usual.
    Absolute MRoPE and protected-state token offsets never use retained KV length.
    """
    bb = net.bb
    factory = _context_factory(context_factory)
    embeds, positions, counter, answer, info = net.prefix(steps, record)
    plan = plan_history_kv(bb, steps, record, info, embeds.shape[1], policy, recent_steps)
    cache = bb.new_cache()
    bb.lm(embeds[:, :plan.boundary], positions[:, :plan.boundary], cache=cache,
          use_cache=True, protected_state_context=factory(boundary=plan.boundary, token_offset=0))
    lengths = [cache.layers[i].keys.shape[-2] for i in bb.full_layers]
    if not lengths or any(length != plan.boundary for length in lengths):
        raise RuntimeError("all full-attention caches must stop at the original visual boundary")
    before = _linear_signature(cache, bb.linear_layers)
    before_bytes = _kv_bytes(bb, cache)
    if policy == "drop_old_visual" and plan.dropped_visual_tokens:
        keep = torch.tensor(plan.keep_indices, dtype=torch.long, device=embeds.device)
        bb.evict(cache, keep)
    if before != _linear_signature(cache, bb.linear_layers):
        raise RuntimeError("FA eviction modified native GDN/conv/protected state")
    if any(cache.layers[i].keys.shape[-2] != len(plan.keep_indices) for i in bb.full_layers):
        raise RuntimeError("not every full-attention layer applied the same KV policy")
    audit = {"history_FA_policy": policy, "prefill_tokens": plan.boundary,
             "retained_KV_tokens_before_question": len(plan.keep_indices),
             "dropped_visual_tokens": plan.dropped_visual_tokens,
             "full_attention_layers": list(bb.full_layers),
             "KV_bytes_before_question_before_pruning": before_bytes,
             "KV_bytes_before_question_after_pruning": _kv_bytes(bb, cache),
             "native_linear_and_protected_states_unchanged": True,
             "pruned_before_any_question_token": True, "original_MRoPE_retained": True,
             "absolute_token_offset": plan.boundary,
             "historical_text_KV_retained": True, "one_shot_prefill": True,
             "constant_memory_streaming_claim": False,
             "indirect_history_in_GDN_and_retained_KV_removed": False}
    return HistoryQACache(cache, embeds, positions, counter, answer, info, plan, audit)


def history_answer_logits(net, steps, record, policy="drop_old_visual", *,
                           recent_steps=2, context_factory=None):
    """Teacher-forced gold answer/EOS logits on the disposable pruned QA cache."""
    factory = _context_factory(context_factory)
    bundle = prepare_history_cache(net, steps, record, policy, recent_steps=recent_steps,
                                    context_factory=factory)
    bb, boundary = net.bb, bundle.plan.boundary
    ids = bb.ids(bundle.answer)
    if not ids:
        raise ValueError("a nonempty answer is required for NLL")
    if net.answer_end_token_id is not None:
        ids = ids + [net.answer_end_token_id]
    suffix = bundle.embeds[:, boundary:]
    positions = bundle.positions[:, boundary:]
    if len(ids) > 1:
        suffix = torch.cat([suffix, bb.embed_ids(ids[:-1])], 1)
        positions = torch.cat([positions, bundle.counter.text(len(ids) - 1, bb.device)], 1)
    hidden = bb.lm(suffix, positions, cache=bundle.cache, use_cache=True,
                   protected_state_context=factory(boundary=boundary, token_offset=boundary))
    start = bundle.embeds.shape[1] - boundary - 1
    logits = bb.logits(hidden[:, start:start + len(ids)]).float()
    target = torch.tensor(ids, dtype=torch.long, device=logits.device)
    return logits, target, {**bundle.metadata, **bundle.audit, "answer_tokens": len(ids)}


@torch.no_grad()
def generate_history_answer(net, steps, record, policy="drop_old_visual", *,
                            recent_steps=2, max_new_tokens=8, eos_ids=None,
                            context_factory=None, return_first_logits=False):
    """Raw full-vocabulary greedy generation, with no gold answer input."""
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("positive generation budget required")
    factory = _context_factory(context_factory)
    bundle = prepare_history_cache(net, steps, record, policy, recent_steps=recent_steps,
                                    context_factory=factory)
    bb, boundary = net.bb, bundle.plan.boundary
    if eos_ids is None:
        eos_ids = bb.tokenizer.eos_token_id
    stops = [eos_ids] if type(eos_ids) is int else eos_ids
    if not isinstance(stops, (list, tuple, set, frozenset)) or not stops or any(
            type(i) is not int or i < 0 for i in stops):
        raise ValueError("valid EOS token IDs required")
    hidden = bb.lm(bundle.embeds[:, boundary:], bundle.positions[:, boundary:],
                   cache=bundle.cache, use_cache=True,
                   protected_state_context=factory(boundary=boundary, token_offset=boundary))
    offset = bundle.embeds.shape[1]
    generated, stopped, first = [], None, None
    for index in range(max_new_tokens):
        values = bb.logits(hidden[:, -1:]).float()[0, 0]
        if not bool(torch.isfinite(values).all()) or any(i >= values.numel() for i in stops):
            raise RuntimeError("finite full-vocabulary logits and in-range EOS required")
        if index == 0 and return_first_logits:
            first = values.clone()
        token = int(values.argmax())
        if token in stops:
            stopped = token
            break
        generated.append(token)
        if index + 1 < max_new_tokens:
            hidden = bb.lm(bb.embed_ids([token]), bundle.counter.text(1, bb.device),
                           cache=bundle.cache, use_cache=True,
                           protected_state_context=factory(boundary=boundary, token_offset=offset))
            offset += 1
    result = {"token_ids": generated,
              "response": bb.tokenizer.decode(generated, skip_special_tokens=True),
              "eos": stopped is not None, "truncated": stopped is None,
              "stop_reason": "eos" if stopped is not None else "max_new_tokens",
              "stop_token_id": stopped,
              "predicted_tokens": len(generated) + int(stopped is not None),
              "max_new_tokens": max_new_tokens, "history_attention": bundle.audit}
    return (result, first) if return_first_logits else result
