"""Answer-blind receipts for explicit per-call native generation context."""
from __future__ import annotations

import hashlib
import json
import math

PROTOCOL = "native-calibration-explicit-generation-context-v1"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def generation_context_proof(context, *, question_token_ids, prefix_tokens, prefill_tokens):
    """Bind the ACTUAL prefill context without emitting question/answer tokens.

    This helper never embeds an answer and never owns a cache or mutable model
    state. The one-token decoding view explicitly marks each next query active.
    """
    if (type(prefix_tokens) is not int or type(prefill_tokens) is not int
            or prefill_tokens != prefix_tokens - 1 or prefill_tokens < 1
            or not isinstance(question_token_ids, (list, tuple)) or not question_token_ids
            or any(type(token) is not int or token < 0 for token in question_token_ids)):
        raise ValueError("invalid native context sequence/question token contract")
    fields = (context.history_block_ids, context.block_intervals, context.cutoffs, context.active_queries)
    if any(type(value) is not tuple or len(value) != 1 for value in fields):
        raise ValueError("generation context requires one immutable independent example")
    slots, intervals, cutoffs, masks = fields
    if (len(slots[0]) != prefix_tokens or len(masks[0]) != prefill_tokens
            or any(type(value) is not bool for value in masks[0]) or not any(masks[0])
            or any(type(value) is not int or value < -1 or value >= len(intervals[0]) for value in slots[0])
            or type(cutoffs[0]) not in (int, float) or not math.isfinite(cutoffs[0]) or cutoffs[0] < 0):
        raise ValueError("native generation context dimensions or source addresses differ")
    start = masks[0].index(True)
    if masks[0] != (False,) * start + (True,) * (prefill_tokens - start):
        raise ValueError("native query mask must be one question/assistant suffix")
    previous = -1.
    for interval in intervals[0]:
        if (type(interval) is not tuple or len(interval) != 2
                or any(type(t) not in (int, float) or not math.isfinite(t) for t in interval)
                or not previous < interval[0] < interval[1] <= cutoffs[0]):
            raise ValueError("historical context includes invalid or future source time")
        previous = interval[1]
    if {value for value in slots[0] if value >= 0} != set(range(len(intervals[0]))):
        raise ValueError("historical source coverage differs from prefix slots")
    return {"schema": 1, "protocol": PROTOCOL,
            "history_slot_sha256": _digest(slots), "intervals_sha256": _digest(intervals),
            "cutoff": float(cutoffs[0]), "active_query_mask_sha256": _digest(masks),
            "query_token_ids_sha256": _digest(list(question_token_ids)),
            "context_sha256": _digest(fields), "prefix_tokens": prefix_tokens,
            "prefill_tokens": prefill_tokens, "historical_blocks": len(intervals[0]),
            "query_start": start, "decode_query_active": True,
            "explicit_per_call": True, "carried_lm_state": False}
