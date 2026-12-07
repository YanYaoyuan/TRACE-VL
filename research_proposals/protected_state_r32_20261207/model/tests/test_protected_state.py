"""A100-only tensor contracts for the new operator; never import model weights."""
from __future__ import annotations

import math
import unittest

import torch

from trace_vl.core_vlm.protected_state_torchops import (
    ProtectedHeadGate, ProtectedLayerState, ProtectedStateContext,
    protected_raw_readout,
)


def native_l2norm(value, dim=-1, eps=1e-6):
    return value * torch.rsqrt(value.square().sum(dim=dim, keepdim=True) + eps)


def reference_rule(q, k, v, *, g, beta, initial_state=None,
                   output_final_state=True, use_qk_l2norm_in_kernel=True):
    if not use_qk_l2norm_in_kernel or not output_final_state:
        raise ValueError("contract requires normalized rule with final state")
    q = native_l2norm(q.float(), dim=-1, eps=1e-6) / math.sqrt(q.shape[-1])
    k = native_l2norm(k.float(), dim=-1, eps=1e-6)
    state = (torch.zeros(q.shape[0], q.shape[2], q.shape[-1], v.shape[-1], device=q.device)
             if initial_state is None else initial_state)
    outputs = []
    for i in range(q.shape[1]):
        state = state * g[:, i].exp()[..., None, None]
        residual = v[:, i].float() - torch.einsum("bhk,bhkv->bhv", k[:, i], state)
        state = state + k[:, i, :, :, None] * (beta[:, i, :, None] * residual)[:, :, None, :]
        outputs.append(torch.einsum("bhk,bhkv->bhv", q[:, i], state))
    return torch.stack(outputs, 1).to(v.dtype), state


class ProtectedStateTensorContracts(unittest.TestCase):
    def inputs(self, length=7):
        torch.manual_seed(47)
        return (torch.randn(1, length, 2, 3), torch.randn(1, length, 2, 3),
                torch.randn(1, length, 2, 4), -torch.rand(1, length, 2),
                torch.rand(1, length, 2))

    def test_zero_init_both_arms_are_exact_native(self):
        hidden = torch.randn(1, 7, 8)
        base = torch.randn(1, 7, 2, 4)
        protected = torch.randn_like(base)
        gates = [ProtectedHeadGate(8, 2, arm) for arm in ("protected", "capacity")]
        self.assertEqual(list(gates[0].state_dict()), list(gates[1].state_dict()))
        for gate in gates:
            self.assertTrue(torch.equal(gate(hidden, base, protected, ProtectedStateContext(3)), base))
            self.assertEqual(sum(p.numel() for p in gate.parameters()), 18)

    def test_gate_is_functional_after_norm_and_never_changes_prefix(self):
        hidden = torch.ones(1, 5, 8)
        base = torch.ones(1, 5, 2, 4)
        protected = base * 3
        for arm in ("protected", "capacity"):
            gate = ProtectedHeadGate(8, 2, arm)
            with torch.no_grad():
                gate.gate.bias.fill_(.4)
            out = gate(hidden, base, protected, ProtectedStateContext(2))
            self.assertTrue(torch.equal(out[:, :2], base[:, :2]))
            self.assertFalse(torch.equal(out[:, 2:], base[:, 2:]))

    def test_gate_receives_answer_gradient_at_zero_init(self):
        for arm in ("protected", "capacity"):
            gate = ProtectedHeadGate(8, 2, arm)
            base = torch.ones(1, 5, 2, 4)
            out = gate(torch.ones(1, 5, 8), base, base * 3, ProtectedStateContext(3))
            out[:, 3:].square().sum().backward()
            self.assertGreater(float(gate.gate.weight.grad.norm()), 0.)
            self.assertGreater(float(gate.gate.bias.grad.norm()), 0.)

    def test_teacher_and_private_cache_chunks_agree(self):
        values = self.inputs()
        native, _ = reference_rule(*values[:3], g=values[3], beta=values[4])
        whole, state = protected_raw_readout(*values, native,
            context=ProtectedStateContext(3), rule=reference_rule, normalizer=native_l2norm)
        parts, slot = [], None
        for lo, hi in ((0, 2), (2, 5), (5, 7)):
            part, slot = protected_raw_readout(*(v[:, lo:hi] for v in values),
                native[:, lo:hi], context=ProtectedStateContext(3, lo),
                state=slot, rule=reference_rule, normalizer=native_l2norm)
            parts.append(part)
        self.assertTrue(torch.allclose(whole, torch.cat(parts, 1), atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(state.evidence, slot.evidence))
        self.assertTrue(torch.allclose(state.scratch, slot.scratch))

    def test_evidence_keeps_qa_gradient_to_visual_prefix(self):
        q, k, v, g, beta = self.inputs()
        v.requires_grad_(True)
        native, _ = reference_rule(q, k, v, g=g, beta=beta)
        out, state = protected_raw_readout(q, k, v, g, beta, native,
            context=ProtectedStateContext(3), rule=reference_rule, normalizer=native_l2norm)
        self.assertTrue(state.evidence.requires_grad)
        out[:, -1].square().sum().backward()
        self.assertGreater(float(v.grad[:, :3].norm()), 0.)

    def test_evidence_is_not_decayed_or_overwritten_by_question(self):
        evidence = torch.eye(3).reshape(1, 1, 3, 3)
        saved = evidence.clone()
        slot = ProtectedLayerState(evidence, torch.zeros_like(evidence), 1, 1)
        q = torch.ones(1, 1, 1, 3)
        zero = torch.zeros_like(q)
        out, new = protected_raw_readout(q, zero, zero, torch.full((1, 1, 1), -100.),
            torch.ones(1, 1, 1), zero, context=ProtectedStateContext(1, 1),
            state=slot, rule=reference_rule, normalizer=native_l2norm)
        self.assertTrue(torch.equal(evidence, saved))
        self.assertTrue(torch.equal(new.evidence, saved))
        self.assertGreater(float(out.norm()), .1)

    def test_foreign_or_out_of_order_cache_is_rejected(self):
        values = self.inputs(2)
        native = values[2]
        for state, context in ((None, ProtectedStateContext(1, 2)),
            (ProtectedLayerState(None, None, 1, 3), ProtectedStateContext(2, 1))):
            with self.assertRaises(ValueError):
                protected_raw_readout(*values, native, context=context,
                                      state=state, rule=reference_rule, normalizer=native_l2norm)


if __name__ == "__main__":
    unittest.main()
