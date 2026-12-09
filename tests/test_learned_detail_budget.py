"""Mechanical learned-selector/model wiring checks, never benchmark evidence."""
from dataclasses import dataclass
import gc
import hashlib
import inspect
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
import weakref

import torch
from torch import nn

from trace_vl.core_vlm.detail_budget import detail_budget_pool
from trace_vl.core_vlm.detail_budget_native import attach_detail_budget
from trace_vl.core_vlm.detail_writer import QueryBlindDetailWriter
from trace_vl.core_vlm.learned_detail_budget import (
    FrozenLearnedDetailPool, attach_learned_detail_budget,
    learned_detail_budget_pool, load_frozen_detail_writer,
)
from trace_vl.core_vlm.qa import grid_pool
from trace_vl.v3.positions import PositionCounter


@dataclass
class Step:
    tokens: torch.Tensor
    grid: tuple
    end: float
    frame_times: tuple


class FakeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.))
        self.bb = SimpleNamespace(video_token=99, vision_end=97)
        self.mode, self.pool_grid, self.recent_dense_steps = "grid", (4, 4), 2
        self.native_prefix = "all"
        self.last_full = None

    def architecture_config(self):
        return {"architecture": "fake", "mode": "grid"}

    def full_prefix(self, steps, record):
        ids = record["native_layout"].inputs["input_ids"][0]
        value = ids.float()[None, :, None].repeat(1, 1, 4)/100.
        positions = torch.arange(len(ids)).repeat(3, 1)
        spans = (ids == 99).nonzero().flatten().split([len(step.tokens) for step in steps])
        for index, (step, span) in enumerate(zip(steps, spans)):
            value[0, span] = step.tokens
            positions[:, span] = torch.stack((torch.full_like(span, index*10),
                torch.arange(8).repeat_interleave(8), torch.arange(8).repeat(8)))
        counter = PositionCounter(int(positions.max())+1)
        info = {"mode": "full", "visual_tokens_per_step": [64]*len(steps),
            "frame_times": [t for step in steps for t in step.frame_times], "step_ends": [step.end for step in steps]}
        self.last_full = (value, positions, counter, record["answer_text"], info)
        return self.last_full

    def prefix(self, steps, record):
        # For no-history cases this is exactly the full native recent window.
        if len(steps) == 2:
            return self.full_prefix(steps, record)
        return self.full_prefix(steps, record)

    def forward(self, steps, record):
        return self.scale*self.prefix(steps, record)[0].sum()


def fixture(question="Q?", answer="A", blocks=4):
    generator = torch.Generator().manual_seed(19)
    steps = [Step(torch.randn(64, 4, generator=generator), (8, 8), i+.9, (i+.1, i+.9))
             for i in range(blocks)]
    ids = [3, 4]
    for index in range(blocks):
        ids.extend([10+index, 96]+[99]*64+[97])
    ids.extend([11+ord(char)%40 for char in question]+[7])
    layout = SimpleNamespace(inputs={"input_ids": torch.tensor([ids])},
        frame_times=[list(step.frame_times) for step in steps],
        audit={"video_sha256": "a"*64, "frame_indices": list(range(2*blocks)), "frame_hw": [256, 256]})
    return steps, {"question": question, "answer_text": answer, "native_layout": layout}


class LearnedDetailBudgetTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.writer = QueryBlindDetailWriter(4)

    def attach(self, net, **kwargs):
        return attach_learned_detail_budget(net, self.writer, anchor_pool_fn=grid_pool,
            attach_fn=attach_detail_budget, full_prefix_factory=net.full_prefix, **kwargs)

    def test_actual_learned_scores_win_over_residual_control_and_exclude_anchor_locations(self):
        tokens = torch.ones(64, 4)
        scores = torch.arange(64.)
        result = learned_detail_budget_pool(tokens, (8, 8), scores)
        expected = [25, 27, 29, 31, 40, 43, 44, 47, 57, 59, 61, 63]
        self.assertEqual(result.source_indices[result.is_detail].tolist(), expected)
        self.assertEqual(result.source_indices[~result.is_detail].tolist(), [9, 13, 41, 45])
        residual = detail_budget_pool(tokens, (8, 8), policy="residual")
        self.assertNotEqual(result.source_indices.tolist(), residual.source_indices.tolist())
        self.assertTrue(torch.equal(result.tokens[result.is_detail], tokens[expected]))

    def test_stable_ties_select_earliest_original_patch_and_original_order(self):
        tokens = torch.randn(64, 4)
        result = learned_detail_budget_pool(tokens, (8, 8), torch.zeros(64))
        self.assertEqual(result.source_indices[result.is_detail].tolist(),
            [0, 2, 4, 6, 16, 18, 20, 22, 32, 34, 36, 38])
        self.assertTrue(bool((result.source_indices[1:] > result.source_indices[:-1]).all()))
        self.assertTrue(torch.equal(result.rows*8+result.cols, result.source_indices))

    def test_nondivisible_grid_has_twelve_distinct_cells_and_native_values(self):
        tokens = torch.randn(63, 4)
        result = learned_detail_budget_pool(tokens, (7, 9), torch.arange(63.))
        self.assertEqual(result.tokens.shape, (16, 4))
        self.assertEqual(result.source_indices.unique().numel(), 16)
        cells = []
        for row, col in zip(result.rows[result.is_detail], result.cols[result.is_detail]):
            cells.append((next(i for i in range(4) if i*7//4 <= row < (i+1)*7//4),
                          next(i for i in range(4) if i*9//4 <= col < (i+1)*9//4)))
        self.assertEqual(len(set(cells)), 12)
        torch.testing.assert_close(result.tokens[result.is_detail], tokens[result.source_indices[result.is_detail]])

    def test_budget_sized_grid_remains_exact_native_identity(self):
        tokens = torch.randn(16, 4)
        result = learned_detail_budget_pool(tokens, (4, 4), torch.randn(16))
        self.assertIs(result.tokens, tokens)
        torch.testing.assert_close(result.source_indices, torch.arange(16))

    def test_feature_gradients_survive_but_selection_scores_have_no_QA_gradient(self):
        tokens = torch.randn(64, 4, requires_grad=True)
        scores = torch.randn(64, requires_grad=True)
        result = learned_detail_budget_pool(tokens, (8, 8), scores)
        result.tokens.square().sum().backward()
        self.assertIsNone(scores.grad)
        self.assertTrue(bool(torch.isfinite(tokens.grad).all()))
        self.assertGreater(float(tokens.grad.abs().sum()), 0.)

    def test_real_writer_copy_is_frozen_and_accepts_native_BF16_without_changing_owner(self):
        original = {name: value.detach().clone() for name, value in self.writer.state_dict().items()}
        pool = FrozenLearnedDetailPool(self.writer, anchor_pool_fn=grid_pool)
        tokens = torch.randn(64, 4, dtype=torch.bfloat16, requires_grad=True)
        result = pool(tokens, (8, 8))
        self.assertEqual(result.tokens.dtype, torch.bfloat16)
        self.assertTrue(all(not parameter.requires_grad for parameter in pool.writer.parameters()))
        self.assertTrue(all(parameter.requires_grad for parameter in self.writer.parameters()))
        self.assertTrue(self.writer.training)
        result.tokens.float().sum().backward()
        self.assertTrue(all(parameter.grad is None for parameter in pool.writer.parameters()))
        for name, value in self.writer.state_dict().items():
            torch.testing.assert_close(value, original[name], rtol=0, atol=0)

    def test_reader_autocast_does_not_change_frozen_writer_selection(self):
        pool = FrozenLearnedDetailPool(self.writer, anchor_pool_fn=grid_pool)
        tokens = torch.randn(64, 4)
        expected = pool(tokens, (8, 8))
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            actual = pool(tokens, (8, 8))
        torch.testing.assert_close(actual.source_indices, expected.source_indices, rtol=0, atol=0)

    def test_model_prefix_has_learned_policy_native_MRoPE_equal_budget_and_unchanged_parameters(self):
        net = FakeNet()
        steps, record = fixture()
        names = [(name, id(parameter)) for name, parameter in net.named_parameters()]
        with self.attach(net) as handle:
            actual = net.prefix(steps, record)
            full = net.last_full
            self.assertEqual(actual[4]["visual_tokens_per_step"], [16, 16, 64, 64])
            self.assertIs(actual[2], full[2])
            self.assertEqual(actual[4]["detail_budget"]["policy"], "learned_utility")
            self.assertFalse(actual[4]["detail_budget"]["residual_saliency_used"])
            self.assertFalse(actual[4]["detail_budget"]["trained_writer_claim"])
            self.assertEqual(net.architecture_config()["spatial_compression_policy"], "learned_utility")
            self.assertTrue(net.architecture_config()["writer_frozen_external_component"])
            self.assertEqual(names, [(name, id(parameter)) for name, parameter in net.named_parameters()])
            self.assertEqual(float(net(steps, record)), float(actual[0].sum()))
            chunks = (record["native_layout"].inputs["input_ids"][0] == 99).nonzero().flatten().split([64]*4)
            cursor = output = 0
            for i, chunk in enumerate(chunks):
                lo, hi = int(chunk[0]), int(chunk[-1])+1
                length = lo-cursor
                torch.testing.assert_close(actual[0][:, output:output+length], full[0][:, cursor:lo], rtol=0, atol=0)
                torch.testing.assert_close(actual[1][:, output:output+length], full[1][:, cursor:lo], rtol=0, atol=0)
                output += length
                if i < 2:
                    chosen = handle.last_audit["selections"][i]["source_indices"]
                    torch.testing.assert_close(actual[1][:, output:output+16], full[1][:, lo:hi][:, chosen], rtol=0, atol=0)
                    output += 16
                else:
                    torch.testing.assert_close(actual[0][:, output:output+64], full[0][:, lo:hi], rtol=0, atol=0)
                    output += 64
                cursor = hi
            torch.testing.assert_close(actual[0][:, output:], full[0][:, cursor:], rtol=0, atol=0)

    def test_changed_question_gold_and_seed_do_not_change_actual_writer_selection(self):
        net = FakeNet()
        steps, first = fixture()
        _other, second = fixture("A different longer query?", "B")
        with self.attach(net) as handle:
            net.prefix(steps, first); a = handle.last_audit["selections"]
            net.prefix(steps, second); b = handle.last_audit["selections"]
            self.assertEqual(a, b)
            x = handle.pool(steps[0].tokens, (8, 8), seed=0)
            y = handle.pool(steps[0].tokens, (8, 8), seed=999999)
            torch.testing.assert_close(x.source_indices, y.source_indices, rtol=0, atol=0)

    def test_no_history_and_close_release_all_new_model_references(self):
        net = FakeNet()
        steps, record = fixture(blocks=2)
        expected = net.prefix(steps, record)
        handle = self.attach(net)
        actual = net.prefix(steps, record)
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        self.assertEqual(actual[4]["detail_budget"]["learned_step_scores"], [])
        reference, writer_reference = weakref.ref(net), weakref.ref(handle.pool.writer)
        handle.close()
        self.assertNotIn("prefix", net.__dict__)
        self.assertNotIn("_trace_learned_detail_budget_attachment", net.__dict__)
        self.assertNotIn("_trace_detail_budget_attachment", net.__dict__)
        del net
        gc.collect()
        self.assertIsNone(reference())
        self.assertIsNone(writer_reference())

    def test_other_owner_bad_score_or_fake_checkpoint_proof_are_rejected(self):
        net = FakeNet()
        with self.attach(net):
            with self.assertRaises(ValueError):
                self.attach(net)
        with self.assertRaises(ValueError):
            FrozenLearnedDetailPool(self.writer, proof={"complete": True, "parameter_sha256": "wrong"})
        with self.assertRaises(ValueError):
            learned_detail_budget_pool(torch.ones(64, 4), (8, 8), torch.full((64,), float("nan")))

    def test_complete_supervised_checkpoint_load_and_corruption_rejection(self):
        # Synthetic serialization only; no real label generation or QA training.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); checkpoint = root / "checkpoint-000002"; checkpoint.mkdir()
            labels = root / "labels.json"
            labels.write_text(json.dumps({"schema": "trace-detail-writer-label-manifest-v1", "complete": True, "split": "train"}))
            def sha(path):
                return hashlib.sha256(Path(path).read_bytes()).hexdigest()
            def digest(value):
                return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
            trainer = Path(__file__).resolve().parents[1] / "scripts/train_detail_writer.py"
            run = {"schema": "trace-detail-writer-supervised-run-v1", "arm": "mean",
                "recipe": {"updates": 2, "projection_size": 128, "optimizer": "Adam"},
                "label_manifest": str(labels), "label_manifest_sha256": sha(labels),
                "writer_sha256": sha(inspect.getfile(QueryBlindDetailWriter)),
                "trainer_sha256": sha(trainer), "hard_topk_QA_gradient_claim": False}
            run["id"] = digest(run); (root / "run.json").write_text(json.dumps(run))
            state = self.writer.state_dict()
            fingerprint = hashlib.sha256()
            for name, value in sorted(state.items()):
                value = value.detach().contiguous()
                fingerprint.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
                fingerprint.update(value.view(-1).view(torch.uint8).numpy().tobytes())
            torch.save({"run": run["id"], "update": 2, "model": state, "optimizer": {},
                "torch_rng": torch.get_rng_state(), "python_rng": random.getstate()}, checkpoint / "training.pt")
            receipt = {"complete": True, "run": run["id"], "update": 2,
                "training_sha256": sha(checkpoint / "training.pt"), "parameter_sha256": fingerprint.hexdigest()}
            (checkpoint / "complete.json").write_text(json.dumps(receipt))
            loaded, proof = load_frozen_detail_writer(checkpoint)
            self.assertTrue(proof["complete"])
            self.assertFalse(loaded.training)
            self.assertTrue(all(not parameter.requires_grad for parameter in loaded.parameters()))
            for name, value in loaded.state_dict().items():
                torch.testing.assert_close(value, state[name], rtol=0, atol=0)
            with (checkpoint / "training.pt").open("ab") as stream:
                stream.write(b"corrupted")
            with self.assertRaises(ValueError):
                load_frozen_detail_writer(checkpoint)


if __name__ == "__main__":
    unittest.main()
