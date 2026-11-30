import copy
import hashlib
import json
import math

import numpy as np
import pytest
from trace_vl.core_vlm.protected_gate import gate_decision


def seal(gate):
    value = {key: val for key, val in gate.items() if key != 'id'}
    gate['id'] = hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return gate


def example():
    names = [*[f'prompt_projection_{i}' for i in range(32)],
             'full_vocab_entropy', 'top1_logprob', 'top1_top2_logprob_gap']
    gate = {'method': 'source_weighted_fixed_ridge_branch_utility_v1',
            'feature_names': [f'{branch}.{name}' for branch in ('recent', 'history') for name in names],
            'means': [0.] * 70, 'scales': [1.] * 70, 'coefficients': [0.] * 70,
            'intercept': .05, 'threshold': .05, 'ridge_lambda': 1.,
            'normalization': 'train-only source-balanced population mean/std; constant scale=1',
            'train_sources': 128, 'validation_sources': 32, 'validation_used_for_parameter_updates': False,
            'hyperparameter_search': False, 'intercept_penalized': False,
            'architecture': {'weights': 'Original4B frozen', 'history': 'carried pooled Reservoir8+32',
                             'recent': 'fresh dense recent2 independent prefix', 'matched_compute_claim': False}}
    for name in ('inputs', 'inputs_sha256', 'train_source_ids_sha256', 'train_question_ids_sha256',
                 'validation_source_ids_sha256', 'feature_receipts_sha256'):
        gate[name] = hashlib.sha256(name.encode()).hexdigest()
    branch = {'features': [0.] * 35, 'feature_names': names, 'projection_dim': 32, 'projection_seed': 17}
    return seal(gate), copy.deepcopy(branch), copy.deepcopy(branch)


def test_saved_train_normalization_and_join_order_match_producer_float64_formula():
    gate, recent, history = example()
    gate['means'] = np.linspace(-.5, .5, 70).tolist()
    gate['scales'] = np.linspace(.5, 2., 70).tolist()
    gate['coefficients'] = np.linspace(-.2, .3, 70).tolist()
    recent['features'] = np.linspace(-1., 1., 35).tolist()
    history['features'] = np.linspace(.3, -.7, 35).tolist()
    seal(gate)
    before = copy.deepcopy((gate, recent, history))
    joined = np.asarray([*recent['features'], *history['features']], dtype=np.float64)
    expected = float(((joined - np.asarray(gate['means'])) / np.asarray(gate['scales']))
                     @ np.asarray(gate['coefficients']) + gate['intercept'])
    result = gate_decision(gate, recent, history)
    assert result == {'predicted_utility': expected, 'use_history': expected > .05}
    assert (gate, recent, history) == before


@pytest.mark.parametrize('intercept,selected', [
    (.05, False), (math.nextafter(.05, -math.inf), False), (math.nextafter(.05, math.inf), True),
])
def test_route_uses_strict_frozen_threshold(intercept, selected):
    gate, recent, history = example()
    gate['intercept'] = intercept
    result = gate_decision(seal(gate), recent, history)
    assert result == {'predicted_utility': intercept, 'use_history': selected}


def test_gold_and_validation_metadata_are_never_gate_inputs():
    class NoGoldAccess(dict):
        def get(self, key, default=None):
            if key in ('gold', 'answer', 'answer_mean_ce', 'validation'):
                raise AssertionError('gold or validation data was accessed')
            return super().get(key, default)

        def __getitem__(self, key):
            if key in ('gold', 'answer', 'answer_mean_ce', 'validation'):
                raise AssertionError('gold or validation data was accessed')
            return super().__getitem__(key)

    gate, recent, history = example()
    expected = gate_decision(gate, recent, history)
    recent.update(gold='A', answer_mean_ce=float('nan'), validation=[-1000.])
    history.update(gold='B', answer_mean_ce=float('inf'), validation=[1000.])
    assert gate_decision(gate, NoGoldAccess(recent), NoGoldAccess(history)) == expected
    recent.update(gold='D', answer_mean_ce=100000., validation=[])
    assert gate_decision(gate, NoGoldAccess(recent), NoGoldAccess(history)) == expected


def test_unsealed_weight_mutation_is_rejected():
    gate, recent, history = example()
    gate['coefficients'][0] = 1.
    with pytest.raises(ValueError, match='identity'):
        gate_decision(gate, recent, history)


@pytest.mark.parametrize('field,value', [
    ('scales', [0.] * 70), ('coefficients', [1.] * 69), ('means', [float('nan')] * 70),
    ('threshold', .0), ('ridge_lambda', 2.), ('validation_used_for_parameter_updates', True),
    ('train_sources', 127), ('hyperparameter_search', True),
])
def test_invalid_saved_schema_is_rejected_even_with_updated_digest(field, value):
    gate, recent, history = example()
    gate[field] = value
    with pytest.raises(ValueError):
        gate_decision(seal(gate), recent, history)


@pytest.mark.parametrize('field,value', [
    ('features', [0.] * 34), ('features', [float('inf')] * 35),
    ('feature_names', list(reversed(example()[1]['feature_names']))),
    ('projection_dim', 16), ('projection_seed', 18), ('projection_dim', True),
])
def test_incompatible_features_are_rejected(field, value):
    gate, recent, history = example()
    history[field] = value
    with pytest.raises(ValueError):
        gate_decision(gate, recent, history)


def test_saved_joined_feature_order_is_bound():
    gate, recent, history = example()
    gate['feature_names'][0], gate['feature_names'][35] = gate['feature_names'][35], gate['feature_names'][0]
    with pytest.raises(ValueError, match='names/order'):
        gate_decision(seal(gate), recent, history)
