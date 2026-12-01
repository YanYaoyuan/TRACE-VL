"""A100 CPU-only tensor contracts. Authored but not executed on the authoring PC."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from ordered_visual_adapter import OrderedVisualAdapter, build_adapter
from factory import checkpoint_candidate, load_candidate


def fixture(blocks=6, height=7, width=9, hidden=8, dtype=torch.float32):
    generator = torch.Generator().manual_seed(19)
    dense = torch.randn(blocks, height, width, hidden, generator=generator).to(dtype)
    # Deliberately use a distinct arbitrary baseline: the adapter must add its
    # pooled residual to the supplied tensor, not recompute/renormalize it.
    pooled = torch.randn(blocks, 16, hidden, generator=generator).to(dtype)
    return dense, (height, width), (4, 4), pooled


def nonzero_adapter(kind="ordered", hidden=8):
    torch.manual_seed(7)
    adapter = OrderedVisualAdapter(hidden, kind=kind)
    with torch.no_grad():
        adapter.up.weight.copy_(torch.arange(hidden * 32).reshape(hidden, 32).float() / (hidden * 32))
    return adapter


class OrderedVisualContracts(unittest.TestCase):
    def test_constructor_rejects_unfrozen_design_options(self):
        for kwargs in ({"hidden": 0}, {"hidden": True}, {"hidden": 8, "rank": 16},
                       {"hidden": 8, "rank": 32.0}, {"hidden": 8, "kind": "best"}):
            with self.assertRaises(ValueError):
                OrderedVisualAdapter(**kwargs)

    def test_zero_initialization_exact_supplied_baseline_and_no_input_mutation(self):
        inputs = fixture()
        before = [inputs[0].clone(), inputs[3].clone()]
        adapter = OrderedVisualAdapter(8)
        self.assertTrue(torch.equal(adapter(*inputs), inputs[3]))
        self.assertTrue(torch.equal(inputs[0], before[0]))
        self.assertTrue(torch.equal(inputs[3], before[1]))

    def test_matched_t_s_initial_parameters_names_shapes_and_counts(self):
        torch.manual_seed(11)
        ordered = build_adapter(8, "ordered")
        torch.manual_seed(11)
        symmetric = build_adapter(8, "symmetric")
        self.assertEqual(set(ordered.state_dict()), {"down.weight", "up.weight"})
        self.assertEqual(sum(p.numel() for p in ordered.parameters()), 64 * 8)
        for name, value in ordered.state_dict().items():
            self.assertTrue(torch.equal(value, symmetric.state_dict()[name]))
            self.assertEqual(value.dtype, torch.float32)
        self.assertEqual(ordered.architecture_config()["added_parameters"], symmetric.architecture_config()["added_parameters"])

    def test_irregular_nonoverlapping_bins_of_residual_not_adaptive_pooling(self):
        dense, spatial, target, supplied = fixture()
        adapter = nonzero_adapter()
        actual = adapter(dense, spatial, target, supplied)
        current, previous = dense[1:4], dense[:3]
        signal = (current - previous) / (2 ** .5)
        signal = signal * torch.rsqrt(signal.square().mean(-1, keepdim=True) + adapter.eps)
        residual = adapter.up(torch.nn.functional.gelu(adapter.down(signal)))
        expected = supplied.clone()
        index = 0
        for row in range(4):
            for col in range(4):
                region = residual[:, row * 7 // 4:(row + 1) * 7 // 4, col * 9 // 4:(col + 1) * 9 // 4]
                expected[1:4, index] += region.mean((1, 2))
                index += 1
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_first_history_and_recent_baselines_unchanged_after_training(self):
        inputs = fixture()
        output = nonzero_adapter()(*inputs)
        self.assertTrue(torch.equal(output[0], inputs[3][0]))
        self.assertTrue(torch.equal(output[-2:], inputs[3][-2:]))
        self.assertFalse(torch.equal(output[1:-2], inputs[3][1:-2]))

    def test_recent_or_later_history_cannot_change_earlier_history(self):
        dense, spatial, target, pooled = fixture()
        adapter = nonzero_adapter()
        expected = adapter(dense, spatial, target, pooled)
        changed = dense.clone()
        changed[3:] = changed[3:] * 100 + 5
        actual = adapter(changed, spatial, target, pooled)
        self.assertTrue(torch.equal(actual[:3], expected[:3]))
        self.assertTrue(torch.equal(actual[-2:], expected[-2:]))

    def test_symmetric_new_branch_invariant_to_pair_swap_ordered_branch_changes(self):
        dense, spatial, target, pooled = fixture(blocks=4)
        swapped = dense.clone()
        swapped[:2] = dense[:2].flip(0)
        for kind in ("ordered", "symmetric"):
            adapter = nonzero_adapter(kind)
            first = adapter(dense, spatial, target, pooled)[1]
            second = adapter(swapped, spatial, target, pooled)[1]
            if kind == "symmetric":
                self.assertTrue(torch.equal(first, second))
            else:
                self.assertFalse(torch.equal(first, second))

    def test_static_pair_has_zero_ordered_residual(self):
        dense, spatial, target, pooled = fixture(blocks=4)
        dense[1] = dense[0]
        output = nonzero_adapter()(dense, spatial, target, pooled)
        self.assertTrue(torch.equal(output, pooled))

    def test_nonlinear_change_is_formed_before_regional_mean(self):
        dense = torch.zeros(4, 8, 8, 8)
        dense[1, ::2, :, 0] = 1
        dense[1, 1::2, :, 0] = -1
        supplied = torch.zeros(4, 16, 8)
        adapter = OrderedVisualAdapter(8)
        with torch.no_grad():
            adapter.down.weight.zero_()
            adapter.down.weight[:, 0] = 1
            adapter.up.weight.fill_(.1)
        # Every regional feature difference averages to zero before the
        # nonlinearity; the dense nonlinear representation can retain variation.
        self.assertTrue(torch.equal(dense[1].mean((0, 1)), torch.zeros(8)))
        actual = adapter(dense, (8, 8), (4, 4), supplied)
        self.assertTrue(bool((actual[1] > 0).all()))
        self.assertTrue(torch.equal(actual[0], supplied[0]))

    def test_k2_and_k3_exact_identity_with_connected_finite_full_parameter_zeros(self):
        for blocks in (2, 3):
            adapter = nonzero_adapter()
            inputs = fixture(blocks=blocks)
            output = adapter(*inputs)
            self.assertTrue(torch.equal(output, inputs[3]))
            output.sum().backward()
            for parameter in adapter.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertEqual(parameter.grad.shape, parameter.shape)
                self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
                self.assertEqual(float(parameter.grad.abs().sum()), 0.)

    def test_native_k2_no_temporal_output_emitted_requires_prefix_zero_anchor(self):
        adapter = OrderedVisualAdapter(8)
        inputs = fixture(blocks=2)
        unused_temporal_output = adapter(*inputs)
        # Model the native K2 path: it uses dense recent tokens, not the returned
        # temporal tensor. The new native release must anchor the actual prefix.
        native_prefix = inputs[0].reshape(1, -1, 8)
        anchored = native_prefix + adapter.zero_link().to(native_prefix.dtype)
        self.assertTrue(torch.equal(anchored, native_prefix))
        anchored.sum().backward()
        self.assertEqual(unused_temporal_output.shape, (2, 16, 8))
        for parameter in adapter.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertEqual(float(parameter.grad.abs().sum()), 0.)

    def test_two_step_supervised_loss_updates_up_then_down_with_finite_gradients(self):
        for kind in ("ordered", "symmetric"):
            torch.manual_seed(3)
            adapter = OrderedVisualAdapter(8, kind=kind)
            inputs = fixture()
            optimizer = torch.optim.SGD(adapter.parameters(), lr=.1)
            before = {name: value.detach().clone() for name, value in adapter.named_parameters()}
            for update in range(2):
                optimizer.zero_grad(set_to_none=True)
                # A supervised target on emitted historical values, not on a
                # protected recent output, verifies the complete adapter graph.
                target = torch.linspace(-1, 1, 8)[None, None]
                loss = (adapter(*inputs)[1:-2] - target).square().mean()
                loss.backward()
                self.assertTrue(bool(torch.isfinite(loss)))
                for parameter in adapter.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
                self.assertGreater(float(adapter.up.weight.grad.abs().sum()), 0.)
                if update == 0:
                    self.assertEqual(float(adapter.down.weight.grad.abs().sum()), 0.)
                else:
                    self.assertGreater(float(adapter.down.weight.grad.abs().sum()), 0.)
                optimizer.step()
            self.assertFalse(torch.equal(adapter.down.weight, before["down.weight"]))
            self.assertFalse(torch.equal(adapter.up.weight, before["up.weight"]))

    def test_fp32_parameters_and_bfloat16_output_under_cpu_autocast(self):
        adapter = nonzero_adapter()
        inputs = fixture(dtype=torch.bfloat16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            output = adapter(*inputs)
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertTrue(all(p.dtype == torch.float32 for p in adapter.parameters()))
        self.assertTrue(torch.equal(output[0], inputs[3][0]))
        self.assertTrue(torch.equal(output[-2:], inputs[3][-2:]))

    def test_malformed_nonfinite_and_vision_backprop_inputs_fail_closed(self):
        dense, spatial, target, pooled = fixture()
        adapter = OrderedVisualAdapter(8)
        cases = [(dense, (7, 8), target, pooled), (dense, spatial, (2, 8), pooled),
                 (dense, spatial, target, pooled[:, :15]), (dense[:1], spatial, target, pooled[:1]),
                 (dense, spatial, None, pooled), (dense.requires_grad_(), spatial, target, pooled)]
        for inputs in cases:
            with self.assertRaises(ValueError):
                adapter(*inputs)
        dense = dense.detach()
        dense[0, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            adapter(dense, spatial, target, pooled)

    def test_non_fp32_or_nonfinite_parameters_rejected(self):
        inputs = fixture()
        with self.assertRaisesRegex(ValueError, "FP32"):
            OrderedVisualAdapter(8).half()(*inputs)
        adapter = OrderedVisualAdapter(8)
        with torch.no_grad():
            adapter.down.weight[0, 0] = float("inf")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            adapter(*inputs)

    def test_checkpoint_kind_shape_dtype_and_finiteness_binding(self):
        adapter = nonzero_adapter()
        net = SimpleNamespace(temporal=adapter)
        descriptor = adapter.architecture_config()
        saved = checkpoint_candidate(net, descriptor)
        clone = SimpleNamespace(temporal=OrderedVisualAdapter(8))
        load_candidate(clone, descriptor, saved)
        for name, value in adapter.state_dict().items():
            self.assertTrue(torch.equal(value, clone.temporal.state_dict()[name]))
        for change in ("kind", "shape", "dtype", "nonfinite"):
            bad = copy.deepcopy(saved)
            if change == "kind":
                bad["architecture"]["kind"] = "symmetric"
            elif change == "shape":
                bad["temporal_state"]["up.weight"] = bad["temporal_state"]["up.weight"][:1]
            elif change == "dtype":
                bad["temporal_state"]["up.weight"] = bad["temporal_state"]["up.weight"].half()
            else:
                bad["temporal_state"]["up.weight"][0, 0] = float("nan")
            with self.assertRaises(ValueError):
                load_candidate(clone, descriptor, bad)
        f_saved = checkpoint_candidate(SimpleNamespace(), {"pilot_arm": "F"})
        load_candidate(SimpleNamespace(), {"pilot_arm": "F"}, f_saved)
        with self.assertRaisesRegex(ValueError, "tensor contract"):
            load_candidate(SimpleNamespace(temporal=OrderedVisualAdapter(8).half()), descriptor, saved)

    def test_pilot_keeps_contemporaneous_f_and_both_primary_comparisons(self):
        config = json.loads(Path(__file__).with_name("pilot.json").read_text())
        self.assertEqual(set(config["arms"]), {"F", "T", "S"})
        self.assertEqual(config["training"]["updates"], 256)
        self.assertEqual(config["data"]["presentations_per_arm"], 4096)
        self.assertIn("T-minus-F", config["proposed_preregistered_decision"]["primary"])
        self.assertIn("T-minus-S", config["proposed_preregistered_decision"]["primary"])
        self.assertFalse(config["matching"]["all_three_compute_matched_claim"])


if __name__ == "__main__":
    unittest.main()
