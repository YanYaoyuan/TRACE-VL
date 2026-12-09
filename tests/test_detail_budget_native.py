"""CPU fake-native packing checks; no real VLM, decoder or producer import."""
from dataclasses import dataclass
import gc
from types import SimpleNamespace
import unittest
import weakref

import torch
from torch import nn

from trace_vl.core_vlm.detail_budget import detail_budget_pool
from trace_vl.core_vlm.detail_budget_native import attach_detail_budget
from trace_vl.core_vlm.qa import grid_pool
from trace_vl.v3.positions import PositionCounter


@dataclass
class ForeignVisualStep:
    # Deliberately not the producer's VisualStep type.
    tokens: torch.Tensor
    grid: tuple
    end: float
    frame_times: tuple


class FakeNativeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.))
        self.bb = SimpleNamespace(video_token=99, vision_end=97)
        self.mode, self.pool_grid, self.recent_dense_steps = "grid", (4, 4), 2
        self.native_prefix, self.answer_end_token_id = "all", 2
        self.last_full = None

    def architecture_config(self):
        return {"architecture": "fake-native", "mode": self.mode}

    def full_prefix(self, steps, record):
        ids = record["native_layout"].inputs["input_ids"][0]
        embeds = ids.float()[None, :, None] * torch.tensor([.01, .02, .03, .04])[None, None]
        visual = (ids == 99).nonzero().flatten().split([s.grid[0] * s.grid[1] for s in steps])
        positions = torch.arange(len(ids)).repeat(3, 1)
        for time, (step, indices) in enumerate(zip(steps, visual)):
            embeds[0, indices] = step.tokens
            positions[:, indices] = torch.stack([torch.full_like(indices, 10 * time),
                torch.arange(step.grid[0]).repeat_interleave(step.grid[1]),
                torch.arange(step.grid[1]).repeat(step.grid[0])])
        counter = PositionCounter(int(positions.max()) + 1)
        info = {"mode": "full", "visual_tokens_per_step": [len(s.tokens) for s in steps],
            "frame_times": [t for s in steps for t in s.frame_times], "step_ends": [s.end for s in steps]}
        self.last_full = (embeds, positions, counter, record["answer_text"], info)
        return self.last_full

    def prefix(self, steps, record):
        embeds, positions, counter, answer, info = self.full_prefix(steps, record)
        ids = record["native_layout"].inputs["input_ids"][0]
        chunks = (ids == 99).nonzero().flatten().split([len(s.tokens) for s in steps])
        parts, coords, counts, cursor = [], [], [], 0
        for i, (step, indices) in enumerate(zip(steps, chunks)):
            lo, hi = int(indices[0]), int(indices[-1]) + 1
            parts.append(embeds[:, cursor:lo])
            coords.append(positions[:, cursor:lo])
            if i < len(steps) - 2:
                pooled, rows, cols = grid_pool(embeds[0, lo:hi], step.grid, (4, 4))
                parts.append(pooled[None]); coords.append(positions[:, lo:hi][:, rows * step.grid[1] + cols])
                counts.append(16)
            else:
                parts.append(embeds[:, lo:hi]); coords.append(positions[:, lo:hi]); counts.append(len(step.tokens))
            cursor = hi
        parts.append(embeds[:, cursor:]); coords.append(positions[:, cursor:])
        return torch.cat(parts, 1), torch.cat(coords, 1), counter, answer, {**info, "mode": "grid", "visual_tokens_per_step": counts}

    def answer_logits(self, steps, record):
        # Existing methods must dispatch to the attached INSTANCE prefix.
        return self.prefix(steps, record)[0].sum()


def example(question="Which object?", answer="A", qid="one", blocks=4):
    steps = []
    ids = [4, 5]
    for i in range(blocks):
        tokens = torch.arange(8 * 8 * 4, dtype=torch.float32).reshape(64, 4).sin() + i
        steps.append(ForeignVisualStep(tokens, (8, 8), i + .9, (i + .1, i + .9)))
        ids.extend([8 + i, 96] + [99] * 64 + [97])
    ids.extend([11 + ord(char) % 40 for char in question] + [7])
    layout = SimpleNamespace(inputs={"input_ids": torch.tensor([ids])},
        frame_times=[list(step.frame_times) for step in steps],
        audit={"video_sha256": "a" * 64, "frame_indices": list(range(2 * blocks)), "frame_hw": [256, 256],
               "input_ids_sha256": "question-dependent-" + qid})
    return steps, {"id": qid, "question": question, "answer_text": answer, "query_time": blocks,
                   "native_layout": layout}


class DetailBudgetNativeTests(unittest.TestCase):
    def attach(self, net, policy):
        return attach_detail_budget(net, policy=policy, pool_fn=detail_budget_pool,
                                    full_prefix_factory=net.full_prefix)

    def test_grid4_is_elementwise_original_prefix_and_preserves_parameters(self):
        net = FakeNativeNet()
        steps, record = example()
        original = net.prefix(steps, record)
        names = list(net.named_parameters())
        with self.attach(net, "grid4") as handle:
            actual = net.prefix(steps, record)
            self.assertTrue(torch.equal(actual[0], original[0]))
            self.assertTrue(torch.equal(actual[1], original[1]))
            self.assertEqual(actual[2].pos, original[2].pos)
            self.assertEqual(actual[3:], original[3:])
            self.assertIs(handle.net, net)
            self.assertIs(handle.bb, net.bb)
            self.assertEqual(handle.answer_end_token_id, 2)
            self.assertEqual(list(net.named_parameters()), names)
        self.assertNotIn("prefix", net.__dict__)
        self.assertNotIn("architecture_config", net.__dict__)

    def test_detail_preserves_native_coordinates_recent_text_and_counter(self):
        net = FakeNativeNet()
        steps, record = example()
        with self.attach(net, "residual") as handle:
            actual = net.prefix(steps, record)
            full = net.last_full
            self.assertIs(actual[2], full[2])
            self.assertEqual(actual[3], full[3])
            ids = record["native_layout"].inputs["input_ids"][0]
            chunks = (ids == 99).nonzero().flatten().split([64] * len(steps))
            cursor = output = 0
            for i, chunk in enumerate(chunks):
                lo, hi = int(chunk[0]), int(chunk[-1]) + 1
                text = lo - cursor
                self.assertTrue(torch.equal(actual[0][:, output:output + text], full[0][:, cursor:lo]))
                self.assertTrue(torch.equal(actual[1][:, output:output + text], full[1][:, cursor:lo]))
                output += text
                if i < len(steps) - 2:
                    chosen = handle.last_audit["selections"][i]["source_indices"]
                    self.assertTrue(torch.equal(actual[1][:, output:output + 16], full[1][:, lo:hi][:, chosen]))
                    output += 16
                else:
                    self.assertTrue(torch.equal(actual[0][:, output:output + 64], full[0][:, lo:hi]))
                    self.assertTrue(torch.equal(actual[1][:, output:output + 64], full[1][:, lo:hi]))
                    output += 64
                cursor = hi
            self.assertTrue(torch.equal(actual[0][:, output:], full[0][:, cursor:]))
            self.assertTrue(torch.equal(actual[1][:, output:], full[1][:, cursor:]))
            self.assertEqual(actual[4]["native_visual_end_boundary"], int(chunks[-1][-1]) + 2 - 2 * 48)

    def test_question_gold_and_ID_do_not_change_random_visual_selection(self):
        net = FakeNativeNet()
        steps, first = example("First question?", "A", "first")
        _steps, second = example("An unrelated much longer question?", "B", "other")
        with self.attach(net, "random") as handle:
            net.prefix(steps, first)
            a = handle.last_audit["selections"]
            net.prefix(steps, second)
            b = handle.last_audit["selections"]
            self.assertEqual(a, b)

    def test_all_policies_have_equal_token_budget_and_restore_without_cross_instance_changes(self):
        steps, record = example()
        lengths = []
        untouched = FakeNativeNet()
        for policy in ("grid4", "random", "residual"):
            net = FakeNativeNet()
            with self.attach(net, policy) as handle:
                result = net.prefix(steps, record)
                lengths.append(result[0].shape[1])
                self.assertEqual(result[4]["visual_tokens_per_step"], [16, 16, 64, 64])
                self.assertTrue(torch.equal(net.answer_logits(steps, record), result[0].sum()))
                self.assertEqual(net.architecture_config()["spatial_compression_policy"], policy)
                self.assertNotIn("prefix", untouched.__dict__)
            self.assertTrue(handle.closed)
        self.assertEqual(len(set(lengths)), 1)

    def test_no_history_returns_exact_native_baseline(self):
        steps, record = example(blocks=2)
        net = FakeNativeNet()
        expected = net.prefix(steps, record)
        with self.attach(net, "residual"):
            actual = net.prefix(steps, record)
            self.assertTrue(torch.equal(expected[0], actual[0]))
            self.assertTrue(torch.equal(expected[1], actual[1]))
            self.assertEqual(expected[4], actual[4])

    def test_second_owner_is_rejected(self):
        net = FakeNativeNet()
        with self.attach(net, "residual"):
            with self.assertRaisesRegex(ValueError, "already has"):
                self.attach(net, "random")

    def test_close_does_not_keep_model_alive_through_bound_methods(self):
        net = FakeNativeNet()
        reference = weakref.ref(net)
        handle = self.attach(net, "residual")
        handle.close()
        del net
        gc.collect()
        self.assertIsNone(reference())


if __name__ == "__main__":
    unittest.main()
