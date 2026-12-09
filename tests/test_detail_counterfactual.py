"""CPU fake-native mechanical interventions; no real teacher/model construction."""
from dataclasses import dataclass
import gc
from types import SimpleNamespace
import unittest
import weakref

import torch
from torch import nn

from trace_vl.core_vlm.detail_counterfactual import attach_region_ablation
from trace_vl.v3.positions import PositionCounter


@dataclass
class ForeignStep:
    tokens: torch.Tensor
    grid: tuple
    end: float
    frame_times: tuple


class FakeTeacher(nn.Module):
    native_prefix = "all"

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.))
        self.bb = SimpleNamespace(video_token=99, vision_end=97)
        self.answer_end_token_id = 2
        self.last_full = None

    def prefix(self, steps, record):
        raise AssertionError("Teacher reference must bypass the original grid prefix")

    def architecture_config(self):
        return {"architecture": "fake-grid-native-parent"}

    def full_prefix(self, steps, record):
        ids = record["native_layout"].inputs["input_ids"][0]
        embeds = ids.float()[None, :, None] * torch.tensor([.1, .2, .3, .4])[None, None]
        positions = torch.arange(len(ids)).repeat(3, 1)
        chunks = (ids == 99).nonzero().flatten().split([len(step.tokens) for step in steps])
        for i, (step, indices) in enumerate(zip(steps, chunks)):
            embeds[0, indices] = step.tokens
            h, w = step.grid
            positions[:, indices] = torch.stack([torch.full_like(indices, i * 10),
                torch.arange(h).repeat_interleave(w), torch.arange(w).repeat(h)])
        counter = PositionCounter(int(positions.max()) + 1)
        info = {"mode": "full", "recent_dense_steps": 0,
            "visual_tokens_per_step": [len(step.tokens) for step in steps],
            "frame_times": [time for step in steps for time in step.frame_times],
            "step_ends": [step.end for step in steps]}
        self.last_full = (embeds, positions, counter, record["answer_text"], info)
        return self.last_full

    def answer_logits(self, steps, record):
        # A dispatch probe only. It is NOT a fabricated QA/NLL label generator.
        return self.prefix(steps, record)[0].sum() * self.weight


def example(question="Which event?", answer="A", qid="first", grid=(7, 9), blocks=4):
    ids, steps = [4, 5], []
    for i in range(blocks):
        tokens = torch.arange(grid[0] * grid[1] * 4, dtype=torch.float32).reshape(-1, 4) + i * 1000
        steps.append(ForeignStep(tokens, grid, i + .9, (i + .1, i + .9)))
        ids.extend([10 + i, 96] + [99] * len(tokens) + [97])
    ids.extend([11 + ord(char) % 40 for char in question] + [7])
    layout = SimpleNamespace(inputs={"input_ids": torch.tensor([ids])},
        frame_times=[list(step.frame_times) for step in steps],
        audit={"video_sha256": "a" * 64, "frame_indices": list(range(2 * blocks)),
               "frame_hw": [224, 288], "input_ids_sha256": "question-dependent-" + qid})
    return steps, {"id": qid, "question": question, "answer_text": answer, "query_time": blocks,
                   "observation": {"start": 0., "end": float(blocks)}, "native_layout": layout}


class DetailCounterfactualTests(unittest.TestCase):
    def attach(self, net, targets=(), region=None, **kwargs):
        return attach_region_ablation(net, targets, region, full_prefix_factory=net.full_prefix, **kwargs)

    def test_reference_is_full_native_and_keeps_original_objects(self):
        net = FakeTeacher()
        steps, record = example()
        with self.attach(net) as handle:
            result = net.prefix(steps, record)
            full = net.last_full
            self.assertIs(result[0], full[0])
            self.assertIs(result[1], full[1])
            self.assertIs(result[2], full[2])
            self.assertEqual(result[3], full[3])
            self.assertEqual(result[4]["visual_tokens_per_step"], [63] * 4)
            self.assertEqual(handle.last_audit["removed_visual_tokens"], 0)
            self.assertTrue(handle.last_audit["full_native_reference"])
            self.assertFalse(handle.last_audit["utility_computed_by_this_wrapper"])

    def test_nondivisible_region_removes_exact_indices_and_original_coordinates(self):
        net = FakeTeacher()
        steps, record = example()
        with self.attach(net, (0,), 15) as handle:
            actual = net.prefix(steps, record)
            full = net.last_full
            audit = handle.last_audit
            intervention = audit["interventions"][0]
            self.assertEqual(intervention["region_bounds"], [5, 7, 6, 9])
            self.assertEqual(intervention["removed_local_native_indices"], [51, 52, 53, 60, 61, 62])
            removed = intervention["removed_original_prefix_indices"]
            keep = torch.ones(full[0].shape[1], dtype=torch.bool)
            keep[removed] = False
            self.assertTrue(torch.equal(actual[0], full[0][:, keep]))
            self.assertTrue(torch.equal(actual[1], full[1][:, keep]))
            self.assertEqual(intervention["removed_native_MRoPE"], full[1][:, removed].tolist())
            self.assertIs(actual[2], full[2])
            self.assertEqual(actual[3], full[3])
            self.assertEqual(actual[4]["visual_tokens_per_step"], [57, 63, 63, 63])
            self.assertEqual(audit["removed_visual_tokens"], 6)
            ids = record["native_layout"].inputs["input_ids"][0]
            end = int((ids == 99).nonzero().flatten()[-1]) + 2
            self.assertEqual(actual[4]["native_visual_end_boundary"], end - 6)

    def test_multiple_old_steps_are_a_joint_intervention_and_recent_steps_are_untouched(self):
        net = FakeTeacher()
        steps, record = example()
        with self.attach(net, (0, 1), 0) as handle:
            result = net.prefix(steps, record)
            self.assertEqual(result[4]["visual_tokens_per_step"], [61, 61, 63, 63])
            self.assertEqual([item["step"] for item in handle.last_audit["interventions"]], [0, 1])
            self.assertEqual(handle.last_audit["removed_visual_tokens"], 4)
            full, ids = net.last_full, record["native_layout"].inputs["input_ids"][0]
            removed = set(handle.last_audit["removed_original_prefix_indices"])
            self.assertTrue(all(int(ids[i]) == 99 for i in removed))
            chunks = (ids == 99).nonzero().flatten().split([63] * 4)
            self.assertFalse(removed & set(chunks[2].tolist()))
            self.assertFalse(removed & set(chunks[3].tolist()))
            self.assertEqual(len(result[0][0]), len(full[0][0]) - 4)

    def test_definition_does_not_depend_on_question_gold_or_ID(self):
        net = FakeTeacher()
        steps, a = example("One question?", "A", "qid-a")
        _steps, b = example("An unrelated longer question?", "B", "qid-b")
        with self.attach(net, (1,), 5) as handle:
            net.prefix(steps, a)
            first = handle.last_audit
            net.prefix(steps, b)
            second = handle.last_audit
            self.assertEqual(first["definition_sha256"], second["definition_sha256"])
            self.assertEqual(first["interventions"], second["interventions"])

    def test_recent_targets_invalid_regions_and_duplicate_owners_are_rejected(self):
        steps, record = example()
        for targets in ((2,), (3,), (10,)):
            net = FakeTeacher()
            with self.attach(net, targets, 0):
                with self.assertRaisesRegex(ValueError, "recent two"):
                    net.prefix(steps, record)
        for targets, region, grid in (((0, 0), 0, (4, 4)), ((0,), 16, (4, 4)), ((), 0, (4, 4)), ((0,), 0, (1, 1))):
            with self.subTest(targets=targets, region=region, grid=grid), self.assertRaises(ValueError):
                self.attach(FakeTeacher(), targets, region, region_grid=grid)
        net = FakeTeacher()
        with self.attach(net, (0,), 0):
            with self.assertRaisesRegex(ValueError, "already has"):
                self.attach(net, (0,), 1)

    def test_inherited_dispatch_parameter_names_and_restore(self):
        net, other = FakeTeacher(), FakeTeacher()
        original_prefix = net.prefix
        steps, record = example()
        parameters = [(name, id(parameter)) for name, parameter in net.named_parameters()]
        with self.attach(net, 0, 0) as handle:
            result = net.prefix(steps, record)
            self.assertTrue(torch.equal(net.answer_logits(steps, record), result[0].sum() * net.weight))
            self.assertEqual([(name, id(parameter)) for name, parameter in net.named_parameters()], parameters)
            self.assertIs(handle.bb, net.bb)
            self.assertEqual(handle.answer_end_token_id, 2)
            self.assertNotIn("prefix", other.__dict__)
        self.assertEqual(net.prefix.__func__, original_prefix.__func__)
        self.assertNotIn("architecture_config", net.__dict__)

    def test_closed_handle_does_not_retain_teacher(self):
        net = FakeTeacher()
        reference = weakref.ref(net)
        handle = self.attach(net)
        handle.close()
        del net
        gc.collect()
        self.assertIsNone(reference())


if __name__ == "__main__":
    unittest.main()
