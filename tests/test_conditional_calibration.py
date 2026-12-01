"""Conditional prototype CPU contracts; source only until A100 admission.

No full model or weights: math uses tiny tensors; wrapper contracts instantiate
only tiny native HF attention modules and a mock append-only DynamicCache.
"""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from trace_vl.core_vlm.conditional_calibration import (
    CalibrationContext,
    HistoricalCalibration,
    install_calibration,
)


def context(qlen=3, *, active=None, ids=(0, 0, 1, 1, -1, -1), cutoff=2.0):
    return CalibrationContext((tuple(ids),), (((.1, .2), (.6, .7)),), (cutoff,),
                              (tuple([False] * (qlen - 1) + [True]) if active is None else tuple(active),))


def tensors(qlen=3, klen=6, heads=2, kv_heads=1, width=4, dtype=torch.float64):
    generator = torch.Generator().manual_seed(31)
    q = torch.randn(1, heads, qlen, width, dtype=dtype, generator=generator)
    k = torch.randn(1, kv_heads, klen, width, dtype=dtype, generator=generator)
    v = torch.randn(1, kv_heads, klen, width, dtype=dtype, generator=generator)
    return q.clone(), q, k, v


@pytest.mark.parametrize("mode", ["conserved", "unnormalized"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_zero_initialization_is_exact_but_has_first_step_parameter_gradients(mode, dtype):
    module = HistoricalCalibration(2, 4, mode)
    values = tensors(dtype=dtype)
    delta = module(*values, context())
    assert delta.shape == (1, 3, 2, 4) and delta.dtype == dtype
    assert torch.equal(delta, torch.zeros_like(delta))
    cotangent = torch.arange(delta.numel(), dtype=torch.float32).reshape(delta.shape) + 1
    (delta.float() * cotangent).sum().backward()
    assert module.weight.grad is not None and bool(torch.isfinite(module.weight.grad).all())
    assert module.bias.grad is not None and bool(torch.isfinite(module.bias.grad).all())
    assert float(module.weight.grad.abs().sum()) > 0
    assert float(module.bias.grad.abs().sum()) > 0


def test_actual_4b_shape_budget_and_matched_parameterizations():
    conserved = nn.ModuleDict({name: HistoricalCalibration(16, 256, "conserved") for name in ("15", "27")})
    unnormalized = nn.ModuleDict({name: HistoricalCalibration(16, 256, "unnormalized") for name in ("15", "27")})
    assert sum(parameter.numel() for parameter in conserved.parameters()) == 65792
    assert list(conserved.state_dict()) == list(unnormalized.state_dict())
    assert all(a.shape == b.shape and torch.equal(a, b)
               for a, b in zip(conserved.state_dict().values(), unnormalized.state_dict().values(), strict=True))


def test_conserved_mode_preserves_history_mass_and_every_nonhistorical_weight():
    module = HistoricalCalibration(2, 4, "conserved").double()
    with torch.no_grad():
        module.bias[:, 0] = 1.2
        module.weight[:, 3, 0] = .8
    delta, audits = module(*tensors(), context(), return_audit=True)
    audit = audits[0]
    old, new, history = audit["native_weights"], audit["calibrated_weights"], audit["history_mask"]
    assert not torch.equal(old, new)
    torch.testing.assert_close((new * history).sum(-1), (old * history).sum(-1), rtol=1e-12, atol=1e-12)
    assert torch.equal(new[~history], old[~history])
    torch.testing.assert_close(new.sum(-1), torch.ones_like(new.sum(-1)), rtol=1e-12, atol=1e-12)
    assert torch.equal(delta[:, :2], torch.zeros_like(delta[:, :2]))


def test_unnormalized_control_can_change_history_mass_with_same_coefficients():
    module = HistoricalCalibration(2, 4, "unnormalized").double()
    with torch.no_grad():
        module.bias.fill_(.8)
    _delta, audits = module(*tensors(), context(), return_audit=True)
    audit = audits[0]
    old, new, history = audit["native_weights"], audit["calibrated_weights"], audit["history_mask"]
    assert not torch.allclose((new * history).sum(-1), (old * history).sum(-1), rtol=1e-8, atol=1e-8)
    torch.testing.assert_close(new.sum(-1), torch.ones_like(new.sum(-1)), rtol=1e-12, atol=1e-12)


def test_query_pre_rope_controls_calibration_independently_of_native_scores():
    module = HistoricalCalibration(2, 4, "conserved").double()
    with torch.no_grad():
        module.weight[:, 0, 0] = 1.0
    q0, q, k, v = tensors()
    first = module(q0, q, k, v, context())
    second = module(-q0, q, k, v, context())
    assert not torch.allclose(first, second, rtol=1e-8, atol=1e-8)


def test_gqa_matches_explicit_repeat_and_blocked_future_values_cannot_change_output():
    module = HistoricalCalibration(2, 4).double()
    with torch.no_grad():
        module.bias[:, 0] = .7
    values = tensors()
    direct = module(*values, context())
    repeated = module(values[0], values[1], values[2].repeat_interleave(2, dim=1),
                      values[3].repeat_interleave(2, dim=1), context())
    torch.testing.assert_close(direct, repeated, rtol=0, atol=0)
    early = context(active=(True, False, False), ids=(0, 0, -1, -1, 1, 1))
    before = module(*values, early)
    changed = values[3].clone()
    changed[:, :, 4:] += 1000
    after = module(values[0], values[1], values[2], changed, early)
    torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_native_boolean_and_additive_masks_agree_and_all_masked_rows_are_finite_zero():
    module = HistoricalCalibration(2, 4).double()
    with torch.no_grad():
        module.bias[:, 0] = .7
    values = tensors()
    allowed = torch.arange(6)[None] <= (torch.arange(3) + 3)[:, None]
    boolean = allowed[None, None]
    additive = torch.where(boolean, 0., -torch.inf).double()
    first = module(*values, context(), attention_mask=boolean)
    second = module(*values, context(), attention_mask=additive)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    empty = module(*values, context(), attention_mask=torch.zeros_like(boolean))
    assert bool(torch.isfinite(empty).all()) and torch.equal(empty, torch.zeros_like(empty))
    with pytest.raises(ValueError, match="future sequence"):
        module(*values, context(active=(True, True, True)), attention_mask=torch.ones_like(boolean))


def test_context_rejects_future_source_pairs_and_absent_historical_cache_keys():
    with pytest.raises(ValueError, match="completed pairs"):
        CalibrationContext(((0,),), (((1., 2.),),), (1.5,), ((True,),))
    values = tensors(qlen=1, klen=4)
    missing = context(qlen=1, ids=(0, 0, -1, -1, 1))
    with pytest.raises(ValueError, match="not yet present"):
        HistoricalCalibration(2, 4).double()(*values, missing)


def test_nonreentrant_overlapping_contexts_match_direct_gradients():
    direct = HistoricalCalibration(2, 4).double()
    with torch.no_grad():
        direct.weight.fill_(.02)
        direct.bias[:, 0] = .4
    checked = copy.deepcopy(direct)
    values = tensors()
    contexts = [context(cutoff=2.), context(cutoff=6., active=(True, False, True))]

    def loss(module, use_checkpoint):
        outputs = []
        for ctx in contexts:
            def apply(q0, ctx=ctx):
                return module(q0, values[1], values[2], values[3], ctx)
            result = checkpoint(apply, values[0], use_reentrant=False) if use_checkpoint else apply(values[0])
            outputs.append(result)
        objective = sum((output * (index + 1)).sum() for index, output in enumerate(outputs))
        objective.backward()
        return outputs

    expected, actual = loss(direct, False), loss(checked, True)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
    for a, b in zip(checked.parameters(), direct.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-10, atol=1e-12)


class DynamicCache:
    """Only the native attention's append-only API; records exact update count."""

    is_compileable = False

    def __init__(self):
        self.slots, self.calls = {}, 0

    def update(self, key, value, index):
        self.calls += 1
        if index in self.slots:
            old_key, old_value = self.slots[index]
            key, value = torch.cat((old_key, key), 2), torch.cat((old_value, value), 2)
        self.slots[index] = (key, value)
        return key, value


def native_fixture():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    config = Qwen3_5TextConfig(hidden_size=8, intermediate_size=16, num_hidden_layers=32,
                             num_attention_heads=2, num_key_value_heads=1, head_dim=4,
                             layer_types=["full_attention"] * 32, attention_dropout=0.)
    config._attn_implementation = "sdpa"

    class Decoder(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.self_attn = hf.Qwen3_5Attention(config, index)
            self.seen = []

        def forward(self, hidden_states, position_embeddings, attention_mask=None,
                    past_key_values=None, **kwargs):
            self.seen.append(tuple(kwargs))
            return self.self_attn(hidden_states, position_embeddings, attention_mask,
                                  past_key_values=past_key_values, **kwargs)

    bb = SimpleNamespace(language_model=SimpleNamespace(layers=nn.ModuleList([Decoder(i) for i in range(32)])))
    calibrators = nn.ModuleDict({str(index): HistoricalCalibration(2, 4) for index in (15, 27)})
    return bb, calibrators


def test_native_wrapper_zero_parity_one_cache_update_and_cleanup():
    bb, modules = native_fixture()
    layer = bb.language_model.layers[15]
    original_layer, original_attention = layer.forward, layer.self_attn.forward
    hidden = torch.randn(1, 3, 8)
    rotations = (torch.ones(1, 3, 4), torch.zeros(1, 3, 4))
    native_cache, patched_cache = DynamicCache(), DynamicCache()
    expected = layer(hidden, rotations, past_key_values=native_cache)[0]
    ctx = CalibrationContext(((0, 1, -1),), (((.1, .2), (.6, .7)),), (2.,), ((False, False, True),))
    handle = install_calibration(bb, modules, strict_hf=False)
    try:
        actual = layer(hidden, rotations, past_key_values=patched_cache, calibration_context=ctx)[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert native_cache.calls == patched_cache.calls == 1
        for a, b in zip(native_cache.slots[15], patched_cache.slots[15], strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        last = torch.randn(1, 1, 8)
        next_rotations = (torch.ones(1, 1, 4), torch.zeros(1, 1, 4))
        expected = original_layer(last, next_rotations, past_key_values=native_cache)[0]
        actual = layer(last, next_rotations, past_key_values=patched_cache,
                       calibration_context=ctx.with_active_queries(((True,),)))[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert native_cache.calls == patched_cache.calls == 2
        bb.language_model.layers[0](hidden, rotations, calibration_context=ctx)
        assert "calibration_context" not in bb.language_model.layers[0].seen[-1]
        with pytest.raises(ValueError, match="already owns"):
            install_calibration(bb, modules, strict_hf=False)
    finally:
        handle.close()
    assert layer.forward.__func__ is original_layer.__func__
    assert layer.self_attn.forward.__func__ is original_attention.__func__
    assert not hasattr(layer, "_trace_calibration_owner")
    assert not hasattr(layer.self_attn, "_trace_calibration_owner")


def test_native_wrapper_nonreentrant_backward_reaches_zero_initialized_calibrators():
    bb, modules = native_fixture()
    handle = install_calibration(bb, modules, strict_hf=False)
    hidden = torch.randn(1, 3, 8, requires_grad=True)
    rotations = (torch.ones(1, 3, 4), torch.zeros(1, 3, 4))
    first = CalibrationContext(((0, 1, -1),), (((.1, .2), (.6, .7)),), (2.,), ((False, False, True),))
    second = first.with_active_queries(((True, False, True),))
    try:
        outputs = []
        for index, ctx in ((15, first), (27, second)):
            def apply(value, index=index, ctx=ctx):
                return bb.language_model.layers[index](value, rotations, calibration_context=ctx)[0]
            outputs.append(checkpoint(apply, hidden, use_reentrant=False))
        sum((output * torch.arange(1, 9, dtype=output.dtype)).sum() for output in outputs).backward()
        for module in modules.values():
            for parameter in module.parameters():
                assert parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
                assert float(parameter.grad.abs().sum()) > 0
    finally:
        handle.close()


def test_factory_maps_only_historical_visual_keys_and_is_answer_blind():
    from trace_vl.core_vlm.calibrated_native import build_native_context

    token = 999
    ids = [10] + [token] * 64 + [11] + [token] * 64 + [12] + [token] * 64 + [13, 801, 802, 14]
    layout = SimpleNamespace(inputs={"input_ids": torch.tensor([ids])}, question="synthetic question")
    record = {"native_layout": layout, "query_time": .7, "answer": 0}
    steps = [SimpleNamespace(grid=(8, 8), frame_times=pair) for pair in ((.1, .2), (.3, .4), (.5, .6))]
    bb = SimpleNamespace(video_token=token, ids=lambda text: [801, 802])
    info = {"visual_tokens_per_step": [16, 64, 64]}
    prefix = len(ids) - 48
    result = build_native_context(bb, steps, record, info, prefix, prefix + 1)
    assert result == build_native_context(bb, steps, {**record, "answer": 1}, info, prefix, prefix + 1)
    assert len(result.history_block_ids[0]) == prefix
    assert result.history_block_ids[0].count(0) == 16
    assert set(result.history_block_ids[0]) == {-1, 0}
    assert result.block_intervals == (((.1, .2),),)
    assert not any(result.active_queries[0][:-4]) and all(result.active_queries[0][-4:])
    duplicate = ids[:-4] + [801, 802, 801, 802]
    bad_layout = SimpleNamespace(inputs={"input_ids": torch.tensor([duplicate])}, question=layout.question)
    with pytest.raises(ValueError, match="unique native question"):
        build_native_context(bb, steps, {**record, "native_layout": bad_layout}, info, len(duplicate) - 48, len(duplicate) - 47)


@pytest.mark.parametrize("fault", ["missing", "shape", "dtype", "nonfinite"])
def test_calibration_loader_rejects_invalid_parameter_sets(tmp_path, fault):
    from trace_vl.core_vlm.calibrated_native import load_calibration_parameters

    modules = nn.ModuleDict({str(index): HistoricalCalibration(2, 4) for index in (15, 27)})
    saved = {"calibrators." + name: value.clone() for name, value in modules.state_dict().items()}
    name = next(iter(saved))
    if fault == "missing":
        saved.pop(name)
    elif fault == "shape":
        saved[name] = saved[name].flatten()
    elif fault == "dtype":
        saved[name] = saved[name].double()
    else:
        saved[name].flatten()[0] = torch.nan
    torch.save({"parameters": saved}, tmp_path / "training.pt")
    with pytest.raises(ValueError):
        load_calibration_parameters(SimpleNamespace(calibrators=modules), tmp_path)

