"""Real-TRAIN native-zero and internal teacher/cached-generation admission."""
from __future__ import annotations

import torch

from trace_vl.v3.positions import PositionCounter

from .native_recent import make_native_qa
from .protected_state_torchops import ProtectedStateContext


@torch.no_grad()
def validate_zero_native(net, steps, record):
    flags = [(module, module.training) for module in net.modules()]
    if any(int(torch.count_nonzero(value)) for value in net.protected_adapters.parameters()):
        raise ValueError("native-zero admission requires the actual zero-initialized gates")
    plain = make_native_qa(net.bb, native_prefix="all", mode="grid", pool_grid=(4, 4),
                           recent_dense_steps=2, answer_end_token_id=net.answer_end_token_id)
    try:
        net.eval()
        plain.eval()
        a, b = net.prefix(steps, record), plain.prefix(steps, record)
        if not torch.equal(a[0], b[0]) or not torch.equal(a[1], b[1]):
            raise ValueError("protected native prefix or MRoPE changed")
        actual, targets, _ = net.answer_logits(steps, record)
        expected, expected_targets, _ = plain.answer_logits(steps, record)
        ga, first_a = net.generate_native(steps, record, max_new_tokens=8,
            eos_ids=net.bb.tokenizer.eos_token_id, return_first_logits=True)
        gb, first_b = plain.generate_native(steps, record, max_new_tokens=8,
            eos_ids=net.bb.tokenizer.eos_token_id, return_first_logits=True)
        if (not torch.equal(actual, expected) or not torch.equal(targets, expected_targets)
                or ga != gb or not torch.equal(first_a, first_b)):
            raise ValueError("zero gates must reproduce native teacher/EOS/raw8/first-all-vocab exactly")
        return {"passed": True, "prefix_embeddings_exact": True, "MRoPE_exact": True,
                "teacher_all_vocab_exact": True, "targets_EOS_exact": True,
                "raw8_exact": True, "first_all_vocab_exact": True,
                "native_visual_end_boundary": a[4]["native_visual_end_boundary"]}
    finally:
        plain.close()
        for module, training in flags:
            module.training = training


@torch.no_grad()
def validate_cached_internal(net, steps, record):
    flags = [(module, module.training) for module in net.modules()]
    try:
        net.eval()
        teacher, targets, _ = net.answer_logits(steps, record)
        embeds, positions, _, _, info = net.prefix(steps, record)
        boundary = info["native_visual_end_boundary"]
        cache = net.bb.new_cache()
        net.bb.lm(embeds[:, :-1], positions[:, :-1], cache=cache, use_cache=True,
            protected_state_context=ProtectedStateContext(boundary, 0))
        offset = int(embeds.shape[1]) - 1
        cursor = PositionCounter(int(positions[0, -1]))
        token = int(record["native_layout"].inputs["input_ids"][0, -1])
        gaps = []
        for index, target in enumerate(targets.tolist()):
            hidden = net.bb.lm(net.bb.embed_ids([token]), cursor.text(1, net.bb.device), cache=cache,
                use_cache=True, protected_state_context=ProtectedStateContext(boundary, offset))
            actual = net.bb.logits(hidden[:, -1:]).float()[0, 0]
            gaps.append(float((actual - teacher[0, index]).abs().max()))
            offset += 1
            token = int(target)
        tolerance = .5 if net.bb.dtype == torch.bfloat16 else 1e-5
        maximum = max(gaps)
        if not maximum <= tolerance:
            raise ValueError("new-model teacher/cached all-vocabulary parity failed")
        return {"passed": True, "teacher_cached_max_all_vocab_logit_gap": maximum,
                "tolerance": tolerance, "targets_including_EOS": len(gaps),
                "scope": "Internal trained protected/capacity model; no required equality to unmodified native after updates"}
    finally:
        for module, training in flags:
            module.training = training
