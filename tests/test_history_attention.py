"""Mechanical CPU checks for pruning a disposable cache before question ingest.

The fake decoder is causal and keeps a differentiable recurrent path. It does
not implement the intervention's span-mapping algorithm or call a real VLM.
"""
from dataclasses import dataclass
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from trace_vl.core_vlm.history_attention import (
    generate_history_answer,
    history_answer_logits,
    plan_history_kv,
    prepare_history_cache,
)
from trace_vl.v3.positions import PositionCounter


@dataclass
class PrivateState:
    evidence: torch.Tensor
    scratch: torch.Tensor
    processed_tokens: int
    boundary: int


def context_factory(*, boundary, token_offset):
    return SimpleNamespace(boundary=boundary, token_offset=token_offset)


def state_snapshot(cache):
    result = {}
    for index in (1, 3):
        for name in ("recurrent_states", "conv_states"):
            for key, tensor in getattr(cache.layers[index], name).items():
                result[(index, name, key)] = (
                    tensor, tensor.data_ptr(), tensor._version, tensor.detach().clone())
    for index, state in cache._trace_protected_state_slots.items():
        for name in ("evidence", "scratch"):
            tensor = getattr(state, name)
            result[(index, name)] = (
                tensor, tensor.data_ptr(), tensor._version, tensor.detach().clone())
    return result


class FakeCache:
    def __init__(self):
        self.layers = [
            SimpleNamespace(keys=None, values=None),
            SimpleNamespace(recurrent_states={0: torch.zeros(1, 1, 1, 4)},
                            conv_states={0: torch.zeros(1, 4, 2)}),
            SimpleNamespace(keys=None, values=None),
            SimpleNamespace(recurrent_states={0: torch.zeros(1, 1, 1, 4)},
                            conv_states={0: torch.zeros(1, 4, 2)}),
        ]
        self._trace_protected_state_slots = {}

    def get_seq_length(self, *args, **kwargs):
        keys = self.layers[0].keys
        return 0 if keys is None else keys.shape[-2]


class FakeBackbone:
    video_token, vision_end = 99, 97
    full_layers, linear_layers = [0, 2], [1, 3]
    device, dtype = torch.device("cpu"), torch.float32

    def __init__(self, *, corrupt=None):
        self.events, self.calls, self.evictions, self.embedding_calls = [], [], [], []
        self.corrupt = corrupt
        self.tokenizer = SimpleNamespace(
            eos_token_id=2,
            decode=lambda ids, **kwargs: " ".join(str(value) for value in ids),
        )
        self.model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=2))
        self.output_weights = torch.tensor([
            [-.3, -.2, -.1, 0.], [.2, .1, -.1, -.2], [.0, -.1, .1, -.1],
            [.1, .0, -.2, .1], [-.1, .2, .0, -.1], [.2, .1, .2, .0],
            [.7, .6, .5, .4],
        ])

    def new_cache(self):
        return FakeCache()

    def ids(self, answer):
        return [1] if answer == "A" else []

    def embed_ids(self, ids):
        self.embedding_calls.append(list(ids))
        ids = torch.tensor(ids, dtype=torch.float32).reshape(1, -1, 1)
        return ids * torch.tensor([.02, .03, .01, .04]).reshape(1, 1, 4)

    def lm(self, embeds, positions, cache=None, use_cache=True,
           attention_mask=None, protected_state_context=None):
        assert cache is not None and use_cache
        context = protected_state_context
        self.events.append("lm")
        self.calls.append({
            "embeds": embeds.detach().clone(), "positions": positions.detach().clone(),
            "boundary": context.boundary, "offset": context.token_offset,
            "cache_length_before": cache.get_seq_length(), "cache": cache,
        })
        previous = cache.layers[1].recurrent_states[0].reshape(1, 1, 4)
        causal = previous + embeds.cumsum(dim=1)
        hidden = embeds + .1 * causal
        final = causal[:, -1:].reshape(1, 1, 1, 4)
        for index in self.linear_layers:
            layer = cache.layers[index]
            layer.recurrent_states[0] = final + (index - 1) * .01
            layer.conv_states[0] = torch.cat(
                [layer.conv_states[0], embeds.transpose(1, 2)], dim=-1)[..., -2:]
        for index in self.full_layers:
            layer = cache.layers[index]
            new = embeds[:, None] + index * .01
            layer.keys = new if layer.keys is None else torch.cat([layer.keys, new], dim=-2)
            values = new + .25
            layer.values = values if layer.values is None else torch.cat([layer.values, values], dim=-2)
        old = cache._trace_protected_state_slots.get(24)
        if context.token_offset == 0:
            evidence = causal[:, context.boundary - 1:context.boundary].reshape(1, 1, 1, 4)
        else:
            evidence = old.evidence
        cache._trace_protected_state_slots[24] = PrivateState(
            evidence, final - evidence, context.token_offset + embeds.shape[1], context.boundary)
        return hidden

    def evict(self, cache, keep):
        self.events.append("evict")
        before = state_snapshot(cache)
        before_keys = {i: cache.layers[i].keys.detach().clone() for i in self.full_layers}
        for index in self.full_layers:
            layer = cache.layers[index]
            layer.keys = layer.keys.index_select(-2, keep)
            layer.values = layer.values.index_select(-2, keep)
        if self.corrupt == "native":
            cache.layers[1].recurrent_states[0].add_(1.)
        elif self.corrupt == "private":
            cache._trace_protected_state_slots[24].scratch.add_(1.)
        self.evictions.append({"before": before, "after": state_snapshot(cache),
                               "before_keys": before_keys, "keep": keep.tolist()})

    def kv_bytes(self, cache):
        return sum(value.numel() * value.element_size() for i in self.full_layers
                   for value in (cache.layers[i].keys, cache.layers[i].values)
                   if value is not None)

    def logits(self, hidden):
        return hidden @ self.output_weights.T


class FakeNet(nn.Module):
    answer_end_token_id = 2

    def __init__(self, emitted=(1, 1, 4), *, corrupt=None):
        super().__init__()
        self.bb = FakeBackbone(corrupt=corrupt)
        self.steps = [SimpleNamespace(grid=(2, 2)) for _ in emitted]
        raw = [10]
        for index in range(len(emitted)):
            raw.extend([70 + index, 98, 99, 99, 99, 99, 97])
        raw.extend([20, 21, 22])
        self.record = {"native_layout": SimpleNamespace(
            inputs={"input_ids": torch.tensor([raw])})}
        # One system token, three nonvisual tokens/block, emitted patches,
        # and a three-token question/assistant suffix.
        tokens = 1 + 3 * len(emitted) + sum(emitted) + 3
        self.prefix_values = nn.Parameter(torch.arange(tokens * 4, dtype=torch.float32)
                                          .reshape(1, tokens, 4) / 100.)
        positions = torch.stack([torch.arange(tokens) * factor + offset
                                 for factor, offset in ((2, 5), (3, 7), (5, 11))])
        positions[:, -3:] = torch.tensor([104, 105, 106])
        self.positions = positions
        self.info = {"visual_tokens_per_step": list(emitted),
                     "visual_tokens_total": sum(emitted),
                     "native_visual_end_boundary": tokens - 3}
        self.answer = "A"

    def prefix(self, steps, record):
        return (self.prefix_values, self.positions.clone(), PositionCounter(107),
                self.answer, dict(self.info))


class HistoryAttentionTests(unittest.TestCase):
    def test_plan_maps_pooled_old_spans_and_retains_all_nonvisual_tokens(self):
        net = FakeNet()
        plan = plan_history_kv(net.bb, net.steps, net.record, net.info, 19,
                               policy="drop_old_visual", recent_steps=1)
        self.assertEqual(plan.boundary, 16)
        self.assertEqual(plan.historical_visual_spans, ((3, 4), (7, 8)))
        self.assertEqual(plan.dropped_visual_tokens, 2)
        self.assertEqual(plan.keep_indices, (0, 1, 2, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15))
        full = plan_history_kv(net.bb, net.steps, net.record, net.info, 19,
                              policy="full", recent_steps=1)
        self.assertEqual(full.keep_indices, tuple(range(16)))
        self.assertEqual(full.dropped_visual_tokens, 0)

    def test_prune_happens_before_question_ingest_on_every_full_layer(self):
        net = FakeNet()
        bundle = prepare_history_cache(net, net.steps, net.record, "drop_old_visual",
                                       recent_steps=1, context_factory=context_factory)
        self.assertEqual(net.bb.events, ["lm", "evict"])
        self.assertEqual(len(net.bb.calls), 1)
        self.assertEqual(net.bb.calls[0]["embeds"].shape[1], 16)
        torch.testing.assert_close(net.bb.calls[0]["embeds"], net.prefix_values[:, :16], rtol=0, atol=0)
        for index in net.bb.full_layers:
            actual = bundle.cache.layers[index].keys
            self.assertEqual(actual.shape[-2], 14)
            expected = net.bb.evictions[0]["before_keys"][index].index_select(
                -2, torch.tensor(bundle.plan.keep_indices))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertLess(bundle.audit["KV_bytes_before_question_after_pruning"],
                        bundle.audit["KV_bytes_before_question_before_pruning"])
        self.assertFalse(bundle.audit["constant_memory_streaming_claim"])

    def test_native_conv_and_private_tensors_keep_identity_version_and_values(self):
        net = FakeNet()
        prepare_history_cache(net, net.steps, net.record, recent_steps=1,
                              context_factory=context_factory)
        before, after = (net.bb.evictions[0][key] for key in ("before", "after"))
        self.assertEqual(set(before), set(after))
        self.assertEqual(len(before), 6)
        for key in before:
            self.assertIs(before[key][0], after[key][0])
            self.assertEqual(before[key][1:3], after[key][1:3])
            torch.testing.assert_close(before[key][3], after[key][3], rtol=0, atol=0)

    def test_detects_an_evictor_that_corrupts_native_or_private_state(self):
        for corrupt in ("native", "private"):
            with self.subTest(corrupt=corrupt):
                net = FakeNet(corrupt=corrupt)
                with self.assertRaisesRegex(RuntimeError, "modified.*state"):
                    prepare_history_cache(net, net.steps, net.record, recent_steps=1,
                                          context_factory=context_factory)

    def test_teacher_suffix_preserves_original_coordinates_and_absolute_offsets(self):
        net = FakeNet()
        logits, targets, info = history_answer_logits(
            net, net.steps, net.record, recent_steps=1, context_factory=context_factory)
        self.assertEqual(logits.shape, (1, 2, 7))
        self.assertEqual(targets.tolist(), [1, 2])
        self.assertEqual(info["dropped_visual_tokens"], 2)
        self.assertEqual(net.bb.events, ["lm", "evict", "lm"])
        first, tail = net.bb.calls
        self.assertEqual((first["offset"], tail["offset"]), (0, 16))
        self.assertEqual(tail["cache_length_before"], 14)
        self.assertNotEqual(tail["offset"], tail["cache_length_before"])
        torch.testing.assert_close(tail["positions"][:, :3], net.positions[:, 16:], rtol=0, atol=0)
        self.assertEqual(tail["positions"][:, 3:].tolist(), [[107], [107], [107]])

    def test_generation_never_embeds_gold_and_uses_absolute_continuation_positions(self):
        net = FakeNet()
        result, first_logits = generate_history_answer(
            net, net.steps, net.record, recent_steps=1, max_new_tokens=3,
            context_factory=context_factory, return_first_logits=True)
        self.assertEqual(result["token_ids"], [6, 6, 6])
        self.assertEqual(first_logits.shape, (7,))
        self.assertEqual(net.bb.embedding_calls, [[6], [6]])
        self.assertEqual([call["offset"] for call in net.bb.calls], [0, 16, 19, 20])
        self.assertEqual(net.bb.calls[2]["positions"].tolist(), [[107], [107], [107]])
        self.assertEqual(net.bb.calls[3]["positions"].tolist(), [[108], [108], [108]])

    def test_generation_stops_without_consuming_the_predicted_eos(self):
        net = FakeNet()
        result = generate_history_answer(
            net, net.steps, net.record, recent_steps=1, max_new_tokens=3,
            eos_ids=[6], context_factory=context_factory)
        self.assertEqual(result["token_ids"], [])
        self.assertEqual(result["stop_token_id"], 6)
        self.assertEqual(result["predicted_tokens"], 1)
        self.assertTrue(result["eos"])
        self.assertEqual(net.bb.embedding_calls, [])
        self.assertEqual(len(net.bb.calls), 2)

    def test_no_historical_visual_tokens_produces_identical_controls(self):
        net = FakeNet(emitted=(4, 4))
        full, full_targets, full_info = history_answer_logits(
            net, net.steps, net.record, "full", recent_steps=2,
            context_factory=context_factory)
        dropped, dropped_targets, drop_info = history_answer_logits(
            net, net.steps, net.record, "drop_old_visual", recent_steps=2,
            context_factory=context_factory)
        torch.testing.assert_close(full, dropped, rtol=0, atol=0)
        torch.testing.assert_close(full_targets, dropped_targets, rtol=0, atol=0)
        self.assertEqual(drop_info["dropped_visual_tokens"], 0)
        self.assertEqual(full_info["retained_KV_tokens_before_question"],
                         drop_info["retained_KV_tokens_before_question"])
        self.assertEqual(net.bb.evictions, [])
        self.assertIsNot(net.bb.calls[0]["cache"], net.bb.calls[2]["cache"])

    def test_prefix_gradient_survives_through_recurrent_memory_after_pruning(self):
        net = FakeNet()
        logits, targets, _ = history_answer_logits(
            net, net.steps, net.record, recent_steps=1, context_factory=context_factory)
        F.cross_entropy(logits[0], targets).backward()
        self.assertIsNotNone(net.prefix_values.grad)
        self.assertTrue(bool(torch.isfinite(net.prefix_values.grad).all()))
        # The explicitly dropped visual values can still affect QA through
        # the carried GDN path. No detach may sever this training graph.
        self.assertGreater(float(net.prefix_values.grad[:, [3, 7]].abs().sum()), 0.)

    def test_invalid_policy_recent_count_and_visual_geometry_fail(self):
        net = FakeNet()
        cases = [
            {"policy": "unknown"}, {"recent_steps": 0}, {"recent_steps": 4},
            {"metadata": {**net.info, "visual_tokens_per_step": [1, 4]}},
            {"metadata": {**net.info, "visual_tokens_per_step": [0, 1, 4]}},
            {"metadata": {**net.info, "visual_tokens_per_step": [5, 1, 4]}},
            {"metadata": {**net.info, "native_visual_end_boundary": 15}},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                args = {"metadata": net.info, "policy": "drop_old_visual", "recent_steps": 1}
                args.update(overrides)
                with self.assertRaises(ValueError):
                    plan_history_kv(net.bb, net.steps, net.record, prefix_tokens=19, **args)

    def test_missing_placeholder_or_final_vision_end_fails(self):
        for position in (3, 21):
            with self.subTest(position=position):
                net = FakeNet()
                net.record["native_layout"].inputs["input_ids"][0, position] = 50
                with self.assertRaises(ValueError):
                    plan_history_kv(net.bb, net.steps, net.record, net.info, 19,
                                    recent_steps=1)

    def test_noncontiguous_native_visual_span_is_rejected(self):
        net = FakeNet()
        ids = net.record["native_layout"].inputs["input_ids"]
        ids[0, 6], ids[0, 7] = 50, 99  # preserve placeholder count, break the first span
        with self.assertRaisesRegex(ValueError, "contiguous"):
            plan_history_kv(net.bb, net.steps, net.record, net.info, 19,
                            recent_steps=1)


if __name__ == "__main__":
    unittest.main()
