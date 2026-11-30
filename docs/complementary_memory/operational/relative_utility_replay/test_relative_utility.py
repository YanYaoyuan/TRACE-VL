"""CPU-only fixtures for the single frozen paired-difference ablation.

Execute on A100 or hosted CI, never on the authoring machine.
"""
import copy
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    'relative_utility_replay_under_test', Path(__file__).with_name('relative_utility_replay.py'))
relative = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(relative)


def branch(values=None):
    return {'features': [0.] * 35 if values is None else np.asarray(values, dtype=np.float64).tolist(),
            'feature_names': [*[f'prompt_projection_{i}' for i in range(32)],
                              'full_vocab_entropy', 'top1_logprob', 'top1_top2_logprob_gap'],
            'projection_dim': 32, 'projection_seed': 17}


def numeric_parameters(parameters):
    return {name: parameters[name]
            for name in ('scales', 'coefficients', 'intercept', 'threshold', 'ridge_lambda')}


def assert_same_parameters(first, second):
    first, second = numeric_parameters(first), numeric_parameters(second)
    for name in first:
        np.testing.assert_allclose(first[name], second[name], rtol=1e-12, atol=1e-12)


def example_sources():
    return [
        {'difference': np.linspace(-.7, .9, 3 * 35).reshape(3, 35),
         'utility': np.array([-.5, 1.2, .3])},
        {'difference': np.linspace(.8, -.2, 2 * 35).reshape(2, 35),
         'utility': np.array([.7, -.9])},
    ]


def test_raw_feature_difference_is_history_minus_recent_and_ignores_gold():
    class NoGoldAccess(dict):
        def get(self, key, default=None):
            if key in ('gold', 'answer', 'answer_mean_ce'):
                raise AssertionError('gold was accessed while forming inference features')
            return super().get(key, default)

        def __getitem__(self, key):
            if key in ('gold', 'answer', 'answer_mean_ce'):
                raise AssertionError('gold was accessed while forming inference features')
            return super().__getitem__(key)

    recent = branch(np.linspace(-.3, .1, 35))
    history = branch(np.linspace(.7, -.4, 35))
    expected = np.asarray(history['features']) - np.asarray(recent['features'])
    before = copy.deepcopy((recent, history))
    actual = relative.feature_difference(recent, history)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0)
    assert np.asarray(actual).shape == (35,)
    assert (recent, history) == before
    recent.update(gold='A', answer_mean_ce=float('nan'))
    history.update(gold='D', answer_mean_ce=float('inf'))
    np.testing.assert_allclose(
        relative.feature_difference(NoGoldAccess(recent), NoGoldAccess(history)), expected,
        rtol=0, atol=0)
    np.testing.assert_allclose(relative.feature_difference(history, recent), -expected, rtol=0, atol=0)


def test_source_balanced_rms_and_ridge_have_an_independent_closed_form():
    first, second = np.zeros((1, 35)), np.zeros((3, 35))
    first[0, 0] = 2.
    parameters = relative.fit_relative([
        {'difference': first, 'utility': np.array([1.])},
        {'difference': second, 'utility': np.full(3, -1.)},
    ])
    # Equal-source weighting gives E[d0²]=2, not the question-weighted 1.
    expected_scales = np.ones(35)
    expected_scales[0] = math.sqrt(2.)
    expected_coefficients = np.zeros(35)
    # E[z0*y]/(E[z0²]+lambda) = (sqrt(2)/2)/(1+1).
    expected_coefficients[0] = math.sqrt(2.) / 4
    np.testing.assert_allclose(parameters['scales'], expected_scales, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(parameters['coefficients'], expected_coefficients, rtol=1e-12, atol=1e-12)
    assert parameters['intercept'] == 0.
    assert parameters['threshold'] == .05 and parameters['ridge_lambda'] == 1.
    # Raw zero difference must predict exactly zero: no centering/intercept prior.
    np.testing.assert_array_equal(relative.predict_relative(parameters, np.zeros((2, 35))), np.zeros(2))


def test_signed_pair_augmentation_leaves_fit_unchanged_and_predictions_are_odd():
    training = example_sources()
    parameters = relative.fit_relative(training)
    augmented = [{'difference': np.concatenate((source['difference'], -source['difference'])),
                  'utility': np.concatenate((source['utility'], -source['utility']))}
                 for source in training]
    assert_same_parameters(parameters, relative.fit_relative(augmented))
    assert parameters['intercept'] == 0.
    evaluation = np.linspace(-1., 1., 4 * 35).reshape(4, 35)
    positive = relative.predict_relative(parameters, evaluation)
    negative = relative.predict_relative(parameters, -evaluation)
    np.testing.assert_allclose(negative, -positive, rtol=1e-12, atol=1e-12)


def test_duplicating_questions_within_one_source_does_not_change_source_weight():
    training = example_sources()
    original = relative.fit_relative(training)
    replicated = [{'difference': np.repeat(training[0]['difference'], 7, axis=0),
                   'utility': np.repeat(training[0]['utility'], 7)}, training[1]]
    assert_same_parameters(original, relative.fit_relative(replicated))


def test_validation_features_and_labels_are_not_accessed_during_fit():
    class Heldout(dict):
        def get(self, key, default=None):
            if key != 'split':
                raise AssertionError('heldout data was read during parameter fitting')
            return super().get(key, default)

        def __getitem__(self, key):
            if key != 'split':
                raise AssertionError('heldout data was read during parameter fitting')
            return super().__getitem__(key)

    training = [dict(source, split='train') for source in example_sources()]
    expected = relative.fit_relative(training)
    heldout = Heldout(split='validation', difference=np.full((5, 35), float('nan')),
                      utility=np.full(5, float('inf')))
    observed = relative.fit_training_partition([training[0], heldout, training[1]])
    assert_same_parameters(expected, observed)
    heldout.update(difference=np.full((11, 35), -1e10), utility=np.full(11, -1e10))
    assert_same_parameters(expected, relative.fit_training_partition([heldout, *training]))


def test_target_clipping_is_fixed_at_five_nats_for_training():
    difference = np.linspace(-.5, .9, 2 * 35).reshape(2, 35)
    large = [{'difference': difference, 'utility': np.array([100., -50.])}]
    clipped = [{'difference': difference, 'utility': np.array([5., -5.])}]
    assert_same_parameters(relative.fit_relative(large), relative.fit_relative(clipped))


def test_predictions_preserve_the_strict_frozen_threshold_boundary():
    parameters = {'scales': [1.] * 35, 'coefficients': [1., *([0.] * 34)],
                  'intercept': 0., 'threshold': .05, 'ridge_lambda': 1.}
    values = [.05, math.nextafter(.05, -math.inf), math.nextafter(.05, math.inf), 0.]
    difference = np.zeros((len(values), 35))
    difference[:, 0] = values
    actual = relative.predict_relative(parameters, difference)
    np.testing.assert_array_equal(actual, values)
    assert (actual > parameters['threshold']).tolist() == [False, False, True, False]


@pytest.mark.parametrize('field,value', [
    ('features', [0.] * 34), ('features', [float('nan'), *([0.] * 34)]),
    ('feature_names', list(reversed(branch()['feature_names']))),
    ('projection_dim', 31), ('projection_seed', 18),
])
def test_feature_schema_and_projection_mismatches_are_rejected(field, value):
    recent, history = branch(), branch()
    history[field] = value
    with pytest.raises(ValueError):
        relative.feature_difference(recent, history)


@pytest.mark.parametrize('source', [
    {'difference': np.zeros((2, 34)), 'utility': np.ones(2)},
    {'difference': np.zeros((2, 35)), 'utility': np.ones(1)},
    {'difference': np.full((2, 35), float('nan')), 'utility': np.ones(2)},
    {'difference': np.zeros((2, 35)), 'utility': np.array([1., float('inf')])},
])
def test_invalid_training_array_shapes_and_nonfinite_values_are_rejected(source):
    with pytest.raises(ValueError):
        relative.fit_relative([source])
