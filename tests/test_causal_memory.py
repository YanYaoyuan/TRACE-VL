"""Causal/state/gradient contracts; execute on A100 or hosted CI only."""
from dataclasses import replace

import pytest
import torch

from trace_vl.core_vlm.causal_memory import CausalCorrespondenceMemoryPool, VisualMemoryState
from trace_vl.core_vlm.qa import grid_pool


def example(*, count=6, hidden=16, grid=(5, 7), target=(2, 3)):
    generator = torch.Generator().manual_seed(41)
    dense = torch.randn(count, *grid, hidden, generator=generator)
    baseline = torch.stack([grid_pool(block.reshape(-1, hidden), grid, target)[0] for block in dense])
    times = [float(i * 2 + .5) for i in range(count)]
    torch.manual_seed(17)
    model = CausalCorrespondenceMemoryPool(hidden, width=8)
    return model, dense, baseline, times, grid, target


def activate(model):
    generator = torch.Generator().manual_seed(19)
    with torch.no_grad():
        model.up.weight.copy_(torch.randn(model.up.weight.shape, generator=generator) * .08)
        model.score.weight.copy_(torch.randn(model.score.weight.shape, generator=generator) * .3)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('module_dtype', [torch.float32, torch.bfloat16])
def test_initial_outputs_are_exact_grid_baseline_including_uneven_regions(dtype, module_dtype):
    model, dense, baseline, times, grid, target = example()
    model = model.to(module_dtype)
    dense = dense.to(dtype)
    baseline = torch.stack([grid_pool(block.reshape(-1, model.hidden), grid, target)[0]
                            for block in dense])
    actual = model(dense, grid, target, baseline, times)
    assert torch.equal(actual, baseline)
    assert actual.dtype == baseline.dtype
    assert model.dense_input and model.requires_times


def test_causal_prefix_does_not_depend_on_later_features_or_times():
    model, dense, baseline, times, grid, target = example()
    activate(model)
    original = model(dense, grid, target, baseline, times)
    changed_dense = dense.clone()
    changed_dense[3:] += 7 * torch.randn_like(changed_dense[3:])
    changed_base = torch.stack([grid_pool(block.reshape(-1, model.hidden), grid, target)[0]
                               for block in changed_dense])
    changed = model(changed_dense, grid, target, changed_base, [*times[:3], 20., 30., 40.])
    assert torch.equal(original[:3], changed[:3])
    assert not torch.equal(original[3:], changed[3:])
    prefix = model(dense[:3], grid, target, baseline[:3], times[:3])
    assert torch.equal(prefix, original[:3])


def test_step_equals_batch_and_old_state_is_caller_owned_unchanged():
    model, dense, baseline, times, grid, target = example()
    activate(model)
    expected = model(dense, grid, target, baseline, times)
    state, emitted = None, []
    for block, base, time in zip(dense, baseline, times, strict=True):
        previous = state
        before = None if state is None else state.memory.clone()
        value, state = model.step(block, grid, target, time, state, baseline=base)
        emitted.append(value)
        if previous is not None:
            assert torch.equal(previous.memory, before)
            assert state is not previous and state.memory is not previous.memory
    assert torch.equal(torch.stack(emitted), expected)
    assert state.memory.shape == (target[0] * target[1], 8)
    assert state.bytes == target[0] * target[1] * 8 * 4
    assert state.time == times[-1]


def test_old_values_and_cross_region_transport_affect_emitted_tokens():
    model, dense, baseline, times, grid, target = example()
    activate(model)
    state = None
    for block, base, time in zip(dense[:3], baseline[:3], times[:3], strict=True):
        _, state = model.step(block, grid, target, time, state, baseline=base)
    current = dense[3]
    carried, _ = model.step(current, grid, target, times[3], state, baseline=baseline[3])
    reset, _ = model.step(current, grid, target, times[3], None, baseline=baseline[3])
    untransported, _ = model.step(current, grid, target, times[3], state,
                                 baseline=baseline[3], transport=False)
    generator = torch.Generator().manual_seed(22)
    different = replace(state, memory=state.memory + torch.randn(state.memory.shape, generator=generator))
    changed, _ = model.step(current, grid, target, times[3], different, baseline=baseline[3])
    assert not torch.allclose(carried, reset)
    assert not torch.allclose(carried, untransported)
    assert not torch.allclose(carried, changed)
    # Reset is independent of whichever source was processed previously.
    repeat, _ = model.step(current, grid, target, times[3], baseline=baseline[3])
    assert torch.equal(reset, repeat)


def test_old_state_conditions_patch_pooling_even_with_output_residual_disabled():
    model, dense, baseline, times, grid, target = example()
    activate(model)
    with torch.no_grad():
        model.up.weight.zero_()
    _, state = model.step(dense[0], grid, target, times[0], baseline=baseline[0])
    carried, _ = model.step(dense[1], grid, target, times[1], state, baseline=baseline[1])
    reset, _ = model.step(dense[1], grid, target, times[1], baseline=baseline[1])
    assert not torch.allclose(carried, reset), 'shared state condition canceled from patch scores'


def test_all_recurrent_paths_get_qa_like_gradients_after_two_updates():
    model, dense, baseline, times, grid, target = example()
    # A learned token decoder stands in for a differentiable LM answer head;
    # the real-Qwen/LoRA joint-gradient flow is checked in the A100 model flow.
    decoder = torch.nn.Linear(model.hidden, 5)
    optimizer = torch.optim.SGD([*model.parameters(), *decoder.parameters()], lr=.2)
    labels = torch.arange(len(dense) * target[0] * target[1]) % 5
    first = None
    for update in range(2):
        optimizer.zero_grad(set_to_none=True)
        output = model(dense, grid, target, baseline, times)
        logits = decoder(output.reshape(-1, model.hidden))
        loss = torch.nn.functional.cross_entropy(logits, labels)
        loss.backward()
        gradients = {name: 0. if p.grad is None else float(p.grad.abs().sum())
                     for name, p in model.named_parameters()}
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        assert decoder.weight.grad.abs().sum() > 0
        if update == 0:
            first = gradients
            assert first['up.weight'] > 0 and first['score.weight'] > 0
        else:
            for name in ('appearance.weight', 'query.weight', 'key.weight', 'predict.weight',
                         'update.weight_ih', 'update.weight_hh', 'log_decay'):
                assert gradients[name] > 0, f'{name} has no recurrent answer gradient'
        optimizer.step()
    assert first['query.weight'] == 0


def test_state_graph_is_not_detached_from_earlier_visual_blocks():
    model, dense, baseline, times, grid, target = example()
    activate(model)
    dense = dense.clone().requires_grad_()
    baseline = torch.stack([grid_pool(block.reshape(-1, model.hidden), grid, target)[0]
                            for block in dense])
    output = model(dense, grid, target, baseline, times)
    output[-1].square().mean().backward()
    assert dense.grad is not None and torch.isfinite(dense.grad).all()
    assert dense.grad[0].abs().sum() > 0, 'state traversal detached earlier visual information'


@pytest.mark.parametrize('times', [[], [0.5] * 6, [0., 1., 2., 3., 4., -1.],
                                  [0., 1., 2., 3., 4., float('nan')]])
def test_bad_timestamp_sequences_are_rejected(times):
    model, dense, baseline, _, grid, target = example()
    with pytest.raises(ValueError):
        model(dense, grid, target, baseline, times)


def test_grid_or_state_mismatch_requires_explicit_reset():
    model, dense, baseline, times, grid, target = example()
    _, state = model.step(dense[0], grid, target, times[0], baseline=baseline[0])
    for invalid in (replace(state, grid=(4, 7)), replace(state, target=(1, 6)),
                    replace(state, memory=state.memory[:, :-1]),
                    replace(state, memory=state.memory.double()),
                    replace(state, memory=torch.full_like(state.memory, float('nan')))):
        with pytest.raises(ValueError, match='state'):
            model.step(dense[1], grid, target, times[1], invalid, baseline=baseline[1])
    with pytest.raises(ValueError, match='increase'):
        model.step(dense[1], grid, target, times[0], state, baseline=baseline[1])
    # No previous state is accepted implicitly after a new-source reset.
    fresh, new = model.step(dense[1], grid, target, times[1], None, baseline=baseline[1])
    assert fresh.shape == baseline[1].shape and new.time == times[1]


@pytest.mark.parametrize('hidden,width', [(True, 8), (16, 0), (1, 8), (16, 2.5)])
def test_invalid_module_dimensions(hidden, width):
    with pytest.raises(ValueError):
        CausalCorrespondenceMemoryPool(hidden, width)


def test_input_validation_and_optional_exact_baseline():
    model, dense, baseline, times, grid, target = example()
    value, _ = model.step(dense[0], grid, target, times[0])
    assert torch.equal(value, baseline[0])
    with pytest.raises(ValueError, match='target'):
        model.step(dense[0], grid, (grid[0] + 1, 1), times[0])
    with pytest.raises(ValueError, match='dense'):
        model.step(dense[0, :, :, :-1], grid, target, times[0])
    with pytest.raises(ValueError, match='baseline'):
        model.step(dense[0], grid, target, times[0], baseline=baseline[0, :-1])
    with pytest.raises(ValueError, match='boolean'):
        model.step(dense[0], grid, target, times[0], transport=0)
    assert isinstance(VisualMemoryState(torch.zeros(6, 8), .5, grid, target), VisualMemoryState)
