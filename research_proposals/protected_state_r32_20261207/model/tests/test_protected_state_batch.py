"""Small A100-executed CPU contracts for genuine native QA microbatches."""
from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from trace_vl.core_vlm.protected_state_torchops import (
    ProtectedHeadGate, ProtectedLayerState, ProtectedStateContext, protected_raw_readout,
)
from test_protected_state import native_l2norm, reference_rule


def values(batch=2, length=7):
    torch.manual_seed(129)
    return (torch.randn(batch, length, 2, 3), torch.randn(batch, length, 2, 3),
            torch.randn(batch, length, 2, 4), -torch.rand(batch, length, 2),
            torch.rand(batch, length, 2))


def read(inputs, boundaries):
    native, _ = reference_rule(*inputs[:3], g=inputs[3], beta=inputs[4])
    return protected_raw_readout(*inputs, native, context=ProtectedStateContext(boundaries),
                                rule=reference_rule, normalizer=native_l2norm)


class ProtectedStateBatchContracts(unittest.TestCase):
    def test_context_has_one_immutable_boundary_per_row(self):
        context = ProtectedStateContext((2, 4), 1)
        self.assertEqual(context.qa_starts(7, 2), (1, 3))
        for boundary in ([2, 4], (), (2, -1)):
            with self.assertRaises(ValueError):
                ProtectedStateContext(boundary).validate(7)
        with self.assertRaises(ValueError):
            context.boundaries(4)

    def test_batched_values_states_and_gradients_match_independent_rows(self):
        original = values()
        batch = [value.clone().requires_grad_() for value in original]
        independent = [value.clone().requires_grad_() for value in original]
        actual, slot = read(batch, (2, 4))
        parts, slots = [], []
        for row, boundary in enumerate((2, 4)):
            part, saved = read([value[row:row + 1] for value in independent], boundary)
            parts.append(part); slots.append(saved)
        expected = torch.cat(parts)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(slot.evidence, torch.cat([saved.evidence for saved in slots]))
        torch.testing.assert_close(slot.scratch, torch.cat([saved.scratch for saved in slots]))
        actual.square().mean().backward(); expected.square().mean().backward()
        for left, right in zip(batch, independent, strict=True):
            torch.testing.assert_close(left.grad, right.grad, atol=2e-6, rtol=2e-6)

    def test_answer_gradient_cannot_reach_another_video(self):
        inputs = [value.clone().requires_grad_() for value in values()]
        actual, _ = read(inputs, (2, 4))
        actual[0, -1].square().sum().backward()
        self.assertGreater(float(inputs[2].grad[0, :2].norm()), 0.)
        for value in inputs:
            self.assertEqual(float(value.grad[1].abs().sum()), 0.)

    def test_gate_uses_each_rows_boundary_and_zero_is_native(self):
        torch.manual_seed(51)
        hidden, base = torch.randn(4, 8, 6), torch.randn(4, 8, 2, 3)
        protected = base + .5
        context = ProtectedStateContext((1, 3, 5, 6))
        for arm in ("capacity", "protected"):
            gate = ProtectedHeadGate(6, 2, arm)
            self.assertTrue(torch.equal(gate(hidden, base, protected, context), base))
            with torch.no_grad():
                gate.gate.bias.fill_(.2)
            actual = gate(hidden, base, protected, context)
            for row, boundary in enumerate(context.boundaries(4)):
                self.assertTrue(torch.equal(actual[row, :boundary], base[row, :boundary]))
                self.assertFalse(torch.equal(actual[row, boundary:], base[row, boundary:]))
            expected = torch.cat([gate(hidden[row:row + 1], base[row:row + 1],
                protected[row:row + 1], ProtectedStateContext(boundary))
                for row, boundary in enumerate(context.boundaries(4))])
            torch.testing.assert_close(actual, expected)

    def test_batch_rejects_carried_generation_state_or_missing_QA(self):
        inputs = values(); native = inputs[2]
        for context, state in ((ProtectedStateContext((2, 4), 1), None),
                (ProtectedStateContext((2, 4)), ProtectedLayerState(None, None, 0, (2, 4))),
                (ProtectedStateContext((2, 7)), None)):
            with self.assertRaises(ValueError):
                protected_raw_readout(*inputs, native, context=context, state=state,
                                      rule=reference_rule, normalizer=native_l2norm)

    def test_native_pack_has_one_LM_call_native_positions_and_question_mean(self):
        from trace_vl.core_vlm.protected_state_native import ProtectedNativeVideoQALoss

        class Backbone:
            device = torch.device("cpu")
            dtype = torch.float32
            calls = 0

            def ids(self, answer):
                return {"one": [1], "two": [2, 3]}[answer].copy()

            def embed_ids(self, ids):
                return torch.tensor(ids, dtype=torch.float32)[None, :, None].expand(1, len(ids), 4) / 10

            def lm(self, embeds, positions, **kwargs):
                self.calls += 1
                self.shape, self.positions = embeds.shape, positions.clone()
                self.mask = kwargs.get("attention_mask")
                self.context = kwargs["protected_state_context"]
                return embeds.cumsum(1)

            def logits(self, hidden):
                if not hasattr(self, "head_shapes"):
                    self.head_shapes = []
                self.head_shapes.append(tuple(hidden.shape))
                return hidden @ (torch.arange(40).reshape(4, 10).float() / 40)

        class Harness(ProtectedNativeVideoQALoss):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.bb, self.answer_end_token_id = Backbone(), 9

            def prefix(self, steps, row):
                length = row["length"]
                embeds = torch.arange(length * 4).reshape(1, length, 4).float() / 100
                positions = torch.arange(length)[None].expand(3, length).clone() + row["offset"]
                counter = SimpleNamespace(text=lambda count, device: torch.arange(
                    length + row["offset"], length + row["offset"] + count, device=device)[None].expand(3, count))
                return embeds, positions, counter, row["answer"], {
                    "native_visual_end_boundary": row["boundary"], "visual_tokens_total": 2}

        records = [{"length": 5, "offset": 3, "boundary": 2, "answer": "one"},
                   {"length": 8, "offset": 20, "boundary": 5, "answer": "two"}]
        net = Harness()
        actual, targets, metadata = net.answer_logits_batch([None, None], records)
        self.assertEqual(net.bb.calls, 1)
        self.assertEqual(net.bb.head_shapes, [(1, 2, 4), (1, 3, 4)])
        self.assertEqual(tuple(net.bb.shape), (2, 10, 4))
        self.assertEqual(tuple(net.bb.positions.shape), (3, 2, 10))
        self.assertEqual(net.bb.context.boundary, (2, 5))
        self.assertEqual(net.bb.mask.sum(-1).tolist(), [6, 10])
        self.assertEqual([item["right_padding_tokens"] for item in metadata], [4, 0])
        expected = [net.answer_logits(None, row) for row in records]
        for left, target, (right, target_expected, _) in zip(actual, targets, expected, strict=True):
            torch.testing.assert_close(left, right[0])
            self.assertTrue(torch.equal(target, target_expected))
        loss, info = net.batch_loss([None, None], records)
        independent = torch.stack([F.cross_entropy(logits[0], target)
                                   for logits, target, _ in expected]).mean()
        torch.testing.assert_close(loss, independent)
        self.assertEqual(info["answer_tokens"], 5)
        self.assertEqual(info["padded_sequence_tokens"], 20)


if __name__ == "__main__":
    unittest.main()
