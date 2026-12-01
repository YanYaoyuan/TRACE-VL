"""T2 mathematical/autograd contracts; run on A100 or hosted CI only."""
import math

import pytest
import torch

from trace_vl.core_vlm.temporal_relation import (
    TemporalRelationAdapter,
    interaction_moments,
    signed_time_features,
)


def example(mode='pair'):
    generator = torch.Generator().manual_seed(71)
    queries = torch.randn(3, 12, generator=generator)
    bank = torch.randn(4, 3, 12, generator=generator)
    times = [.5, 3.5, 17.5, 68.5]
    torch.manual_seed(33)
    adapter = TemporalRelationAdapter(12, width=8, mode=mode)
    return adapter, queries, bank, times, 80.


def activate(adapter):
    generator = torch.Generator().manual_seed(74)
    with torch.no_grad():
        adapter.out.weight.copy_(torch.randn(adapter.out.weight.shape, generator=generator) * .05)


@pytest.mark.parametrize('mode', TemporalRelationAdapter.modes)
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_zero_initialized_delta_preserves_native_query_exactly(mode, dtype):
    adapter, queries, bank, times, cutoff = example(mode)
    queries, bank = queries.to(dtype), bank.to(dtype)
    delta = adapter(queries, bank, times, cutoff)
    assert delta.shape == queries.shape and delta.dtype == dtype
    assert torch.count_nonzero(delta) == 0
    assert torch.equal(queries + delta, queries)


def test_pair_and_marginal_share_every_addressing_and_unary_tensor():
    adapter, queries, bank, times, cutoff = example()
    activate(adapter)
    pair, audit = adapter(queries, bank, times, cutoff, return_audit=True)
    adapter.mode = 'marginal'
    marginal, other = adapter(queries, bank, times, cutoff, return_audit=True)
    for key in ('joint_probabilities', 'marginal_a', 'marginal_b', 'unary_a', 'unary_b',
                'spatial_a', 'spatial_b', 'content_logits', 'time_logits',
                'interaction_values_a', 'interaction_values_b'):
        assert torch.equal(audit[key], other[key]), key
    torch.testing.assert_close(audit['joint_probabilities'].sum((-2, -1)), torch.ones(len(queries)))
    expected = torch.nn.functional.linear(audit['connected_interaction'], adapter.out.weight[:, 16:])
    torch.testing.assert_close(pair - marginal, expected, atol=2e-6, rtol=2e-5)
    assert not torch.allclose(audit['interaction_joint'], audit['interaction_marginal'])


def test_additive_scores_factorize_on_full_cartesian_support():
    adapter, queries, bank, times, cutoff = example()
    with torch.no_grad():
        adapter.query_relation.weight.zero_()
        adapter.query_time.weight.zero_()
    _, audit = adapter(queries, bank, times, cutoff, return_audit=True)
    product = audit['marginal_a'][:, :, None] * audit['marginal_b'][:, None, :]
    torch.testing.assert_close(audit['joint_probabilities'], product, atol=1e-7, rtol=2e-6)
    torch.testing.assert_close(audit['connected_interaction'], torch.zeros_like(audit['connected_interaction']),
                               atol=1e-6, rtol=0)
    assert (audit['joint_probabilities'] > 0).all()  # Diagonal and both temporal directions are allowed.


def test_joint_value_detects_dependence_with_identical_marginals():
    values_a = torch.tensor([[[1., 2.], [-1., -2.]]])
    values_b = torch.tensor([[[3., 4.], [-3., -4.]]])
    correlated = torch.tensor([[[.5, 0.], [0., .5]]])
    anticorrelated = torch.tensor([[[0., .5], [.5, 0.]]])
    left, product_left = interaction_moments(correlated, values_a, values_b)
    right, product_right = interaction_moments(anticorrelated, values_a, values_b)
    assert torch.equal(correlated.sum(-1), anticorrelated.sum(-1))
    assert torch.equal(correlated.sum(-2), anticorrelated.sum(-2))
    assert torch.equal(product_left, product_right) and torch.equal(product_left, torch.zeros_like(left))
    torch.testing.assert_close(left, torch.tensor([[3., 8.]]))
    torch.testing.assert_close(right, -left)
    factorized = correlated.sum(-1)[:, :, None] * correlated.sum(-2)[:, None, :]
    replaced, _ = interaction_moments(factorized, values_a, values_b)
    assert torch.equal(replaced, product_left)


def test_point_mass_retains_uncentered_relation_while_connected_audit_vanishes():
    probabilities = torch.tensor([[[0., 1.], [0., 0.]]])
    values_a = torch.tensor([[[2., 3.], [5., 7.]]])
    values_b = torch.tensor([[[11., 13.], [17., 19.]]])
    joint, marginal = interaction_moments(probabilities, values_a, values_b)
    assert torch.equal(joint, torch.tensor([[34., 57.]]))
    assert torch.equal(joint, marginal) and torch.count_nonzero(joint) > 0


def test_signed_physical_time_is_bounded_retains_magnitude_and_direction():
    delta = torch.tensor([0., 1., 60., 3600., 1e12], dtype=torch.float64)
    features = signed_time_features(delta)
    negative = signed_time_features(-delta)
    assert torch.isfinite(features).all() and (features.norm(dim=-1) <= 1 + 1e-12).all()
    assert torch.equal(features[:, 0], -negative[:, 0])
    assert torch.equal(features[:, 1], negative[:, 1])
    assert not torch.equal(features[1], features[2])
    assert torch.equal(features[0], torch.zeros(2, dtype=features.dtype))


@pytest.mark.parametrize('mode', TemporalRelationAdapter.modes)
def test_bank_permutation_clock_shift_and_input_immutability(mode):
    adapter, queries, bank, times, cutoff = example(mode)
    activate(adapter)
    before, query_before = bank.clone(), queries.clone()
    expected, audit = adapter(queries, bank, times, cutoff, return_audit=True)
    permutation = [2, 0, 3, 1]
    permuted = adapter(queries, bank[permutation], [times[i] for i in permutation], cutoff)
    shifted = adapter(queries, bank, [time + 1e6 for time in times], cutoff + 1e6)
    torch.testing.assert_close(permuted, expected, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(shifted, expected, atol=0, rtol=0)
    assert torch.equal(bank, before) and torch.equal(queries, query_before)
    assert audit['time_logits'].abs().max() <= (2 if mode == 'unary' else 1) + 1e-6
    assert (audit['diagonal_mass'] >= 0).all() and (audit['diagonal_mass'] <= 1).all()


@pytest.mark.parametrize('mode', TemporalRelationAdapter.modes)
def test_all_modes_have_active_matched_parameters_and_receive_gradients_after_update_two(mode):
    adapter, queries, bank, times, cutoff = example(mode)
    layouts = [{name: tuple(p.shape) for name, p in TemporalRelationAdapter(12, 8, kind).named_parameters()}
               for kind in TemporalRelationAdapter.modes]
    assert layouts[0] == layouts[1] == layouts[2]
    decoder = torch.nn.Linear(12, 3)
    optimizer = torch.optim.SGD([*adapter.parameters(), *decoder.parameters()], lr=.2)
    for update in range(2):
        optimizer.zero_grad(set_to_none=True)
        logits = decoder(queries + adapter(queries, bank, times, cutoff))
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2]))
        loss.backward()
        for name, parameter in adapter.named_parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
            if update == 1 or name == 'out.weight':
                assert parameter.grad.abs().sum() > 0, f'{mode}/{name} has no active answer gradient'
            else:
                assert parameter.grad.abs().sum() == 0
        optimizer.step()


def test_gradients_reach_the_query_and_frozen_appearance_interface_without_mutation():
    adapter, queries, bank, times, cutoff = example()
    activate(adapter)
    queries, bank = queries.requires_grad_(), bank.requires_grad_()
    before = bank.detach().clone()
    adapter(queries, bank, times, cutoff).square().mean().backward()
    assert queries.grad is not None and queries.grad.abs().sum() > 0
    assert bank.grad is not None and (bank.grad.abs().sum((1, 2)) > 0).all()
    assert torch.equal(bank.detach(), before)


@pytest.mark.parametrize('blocks', [0, 1])
def test_insufficient_bank_disables_relation_without_padding(blocks):
    adapter, queries, bank, times, cutoff = example()
    activate(adapter)
    output, audit = adapter(queries, bank[:blocks], times[:blocks], cutoff, return_audit=True)
    assert not audit['active'] and torch.equal(output, torch.zeros_like(queries))


@pytest.mark.parametrize('change', ['future', 'duplicate', 'negative', 'nan', 'length', 'cutoff', 'bound'])
def test_noncausal_or_malformed_bank_fails_closed(change):
    adapter, queries, bank, times, cutoff = example()
    if change == 'future':
        times[-1] = cutoff + .1
    elif change == 'duplicate':
        times[-1] = times[0]
    elif change == 'negative':
        times[0] = -.1
    elif change == 'nan':
        bank[0, 0, 0] = math.nan
    elif change == 'length':
        times = times[:-1]
    elif change == 'cutoff':
        cutoff = math.inf
    elif change == 'bound':
        adapter.max_blocks = 3
    with pytest.raises(ValueError):
        adapter(queries, bank, times, cutoff)


@pytest.mark.parametrize('kwargs', [{'width': 1}, {'hidden': True}, {'mode': 'other'},
                                  {'max_blocks': 1}, {'time_scale': 0.}])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        TemporalRelationAdapter(**{'hidden': 12, **kwargs})
