"""Inference for the frozen TRAIN-only protected-recent utility gate.

Only named, gold-free prompt features enter the saved linear predictor. This
module neither fits a model nor chooses a generation policy from answer losses.
The caller must preserve the two independently maintained native prefixes.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

_BRANCH_NAMES = [*[f'prompt_projection_{i}' for i in range(32)],
                 'full_vocab_entropy', 'top1_logprob', 'top1_top2_logprob_gap']
_JOINED_NAMES = [f'{branch}.{name}' for branch in ('recent', 'history') for name in _BRANCH_NAMES]
_ARCHITECTURE = {'weights': 'Original4B frozen', 'history': 'carried pooled Reservoir8+32',
                 'recent': 'fresh dense recent2 independent prefix', 'matched_compute_claim': False}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite_scalar(value, name):
    _require(type(value) in (int, float) and math.isfinite(value), f'{name} must be finite numeric data')
    return float(value)


def _vector(values, length, name):
    _require(isinstance(values, (list, tuple)) and len(values) == length, f'invalid {name} dimension')
    _require(all(type(value) in (int, float) and math.isfinite(value) for value in values),
             f'{name} must contain finite numeric data')
    return np.asarray(values, dtype=np.float64)


def _sha(value, name):
    _require(isinstance(value, str) and len(value) == 64
             and all(char in '0123456789abcdef' for char in value), f'invalid {name} SHA256')


def _parameters(gate):
    _require(isinstance(gate, dict), 'the saved gate must be an object')
    _sha(gate.get('id'), 'gate identity')
    try:
        payload = json.dumps({key: value for key, value in gate.items() if key != 'id'},
                             sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise ValueError('the saved gate must contain finite JSON data') from exc
    _require(hashlib.sha256(payload).hexdigest() == gate['id'], 'saved gate identity mismatch')
    _require(gate.get('method') == 'source_weighted_fixed_ridge_branch_utility_v1', 'unsupported gate method')
    _require(gate.get('feature_names') == _JOINED_NAMES, 'saved gate feature names/order mismatch')
    _require(gate.get('architecture') == _ARCHITECTURE, 'unsupported frozen branch architecture')
    _require(type(gate.get('train_sources')) is int and gate['train_sources'] == 128
             and type(gate.get('validation_sources')) is int and gate['validation_sources'] == 32,
             'saved gate source partition differs from the frozen pilot')
    _require(gate.get('validation_used_for_parameter_updates') is False
             and gate.get('hyperparameter_search') is False and gate.get('intercept_penalized') is False,
             'saved gate must retain the fixed training-only fit contract')
    _require(gate.get('normalization') == 'train-only source-balanced population mean/std; constant scale=1',
             'unsupported gate normalization')
    for name in ('inputs', 'inputs_sha256', 'train_source_ids_sha256', 'train_question_ids_sha256',
                 'validation_source_ids_sha256', 'feature_receipts_sha256'):
        _sha(gate.get(name), name)
    means = _vector(gate.get('means'), 70, 'normalization means')
    scales = _vector(gate.get('scales'), 70, 'normalization scales')
    coefficients = _vector(gate.get('coefficients'), 70, 'gate coefficients')
    _require(bool((scales > 0).all()), 'normalization scales must be positive')
    intercept = _finite_scalar(gate.get('intercept'), 'gate intercept')
    threshold = _finite_scalar(gate.get('threshold'), 'gate threshold')
    _require(threshold == .05 and _finite_scalar(gate.get('ridge_lambda'), 'ridge lambda') == 1.,
             'saved gate fit or route threshold differs from the frozen pilot')
    return means, scales, coefficients, intercept, threshold


def _branch(features, name):
    _require(isinstance(features, dict), f'{name} features must be an object')
    _require(type(features.get('projection_dim')) is int and features['projection_dim'] == 32
             and type(features.get('projection_seed')) is int and features['projection_seed'] == 17,
             f'{name} projection differs from the training extractor')
    _require(features.get('feature_names') == _BRANCH_NAMES, f'{name} feature names/order mismatch')
    # Deliberately read no answer, gold, CE, generated text, or extra metadata.
    return _vector(features.get('features'), 35, f'{name} features')


def gate_decision(gate, recent_features, history_features):
    """Predict utility using immutable training normalization and coefficients.

    Both feature records are emitted by ``protected_recent.branch_features``.
    Their additional keys are ignored; gold-derived CE is never read. History is
    selected strictly above the frozen 0.05-nat threshold. This function does not
    claim a performance guarantee when history is selected, nor matching compute
    between the branches. Generation and exact disabled-history fallback remain
    caller responsibilities.
    """
    means, scales, coefficients, intercept, threshold = _parameters(gate)
    vector = np.concatenate((_branch(recent_features, 'recent'), _branch(history_features, 'history')))
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            predicted = float(((vector - means) / scales) @ coefficients + intercept)
    except FloatingPointError as exc:
        raise ValueError('gate prediction overflowed') from exc
    _require(math.isfinite(predicted), 'gate prediction must be finite')
    return {'predicted_utility': predicted, 'use_history': bool(predicted > threshold)}
