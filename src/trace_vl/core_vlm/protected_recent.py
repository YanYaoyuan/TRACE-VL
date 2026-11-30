"""Gold-free evidence features and hard routing over independent frozen prefixes.

The recent prefix must be freshly replayed from native dense recent blocks.
Dropping old KV from a carried stream does not remove recurrent history. These
helpers do not train or modify the backbone; a caller may train a small router
from training-only answer-loss differences. They do not implement a writer.
"""
from __future__ import annotations

import math
from functools import lru_cache

import torch
from torch.nn import functional as F

from trace_vl.v3.positions import PositionCounter


def _tokens(values, name, *, maximum=None):
    if (not isinstance(values, (list, tuple)) or not values
            or any(type(value) is not int or value < 0 for value in values)
            or maximum is not None and len(values) > maximum):
        raise ValueError(f'{name} must contain nonnegative integer tokens within its budget')


def _projection_config(projection_dim, seed):
    if type(projection_dim) is not int or projection_dim < 1:
        raise ValueError('projection_dim must be a positive integer')
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError('projection seed must be an integer in [0, 2**63)')


@lru_cache(maxsize=16)
def _projection(hidden_size, projection_dim, seed):
    # A private CPU generator leaves global CPU/CUDA RNG untouched. Retain the
    # matrix on CPU so accelerator kernels do not define the feature contract.
    generator = torch.Generator(device='cpu').manual_seed(seed)
    return torch.randn(hidden_size, projection_dim, generator=generator,
                       device='cpu', dtype=torch.float32) / math.sqrt(hidden_size)


def feature_names(projection_dim=32):
    _projection_config(projection_dim, 0)
    return [*[f'prompt_projection_{i}' for i in range(projection_dim)],
            'full_vocab_entropy', 'top1_logprob', 'top1_top2_logprob_gap']


def _check_stream(bb, stream):
    if stream.bb is not bb or stream.cache is None:
        raise ValueError('the stream must belong to this backbone and have a live prefix')
    if any(module.training for module in bb.model.modules()):
        raise ValueError('deterministic branch evidence requires backbone eval mode')
    if type(stream.counter.pos) is not int or stream.counter.pos < 0:
        raise ValueError('the prefix must expose a nonnegative absolute next position')


@torch.no_grad()
def branch_features(bb, stream, tail, *, projection_dim=32, seed=17):
    """Return JSON-serializable query features from a tail-only disposable fork.

    Gold and generated answer tokens are deliberately absent from this API.
    The first features are a unit-normalized deterministic projection of the
    unit-normalized final prompt hidden vector. Remaining features use the
    complete vocabulary, with entropy/log probabilities measured in nats.
    """
    _tokens(tail, 'question tail')
    _projection_config(projection_dim, seed)
    _check_stream(bb, stream)
    snapshot, rng = stream.snapshot(), stream.rng.getstate()
    cache = stream.fork()
    try:
        positions = PositionCounter(stream.counter.pos).text(len(tail), bb.device)
        hidden = bb.lm(bb.embed_ids(tail), positions, cache)
        if hidden.ndim != 3 or hidden.shape[:2] != (1, len(tail)) or hidden.shape[-1] < 1:
            raise ValueError('one final prompt hidden vector is required')
        vector = hidden[0, -1].detach().float().cpu()
        if not bool(torch.isfinite(vector).all()):
            raise ValueError('prompt hidden values must be finite')
        projected = F.normalize(vector, dim=0) @ _projection(len(vector), projection_dim, seed)
        projected = F.normalize(projected, dim=0)
        logits = bb.logits(hidden[:, -1:]).float()
        if (logits.ndim != 3 or logits.shape[:2] != (1, 1) or logits.shape[-1] < 2
                or not bool(torch.isfinite(logits).all())):
            raise ValueError('one finite full-vocabulary logit vector is required')
        logprobs = logits[0, 0].log_softmax(-1)
        best = logprobs.topk(2).values
        features = [*projected.tolist(), float(-(logprobs.exp() * logprobs).sum()),
                    float(best[0]), float(best[0] - best[1])]
        if not all(math.isfinite(value) for value in features):
            raise ValueError('branch features must be finite')
        return {'features': features, 'feature_names': feature_names(projection_dim),
                'projection_dim': projection_dim, 'projection_seed': seed}
    finally:
        del cache
        stream.verify(snapshot)
        if stream.rng.getstate() != rng:
            raise RuntimeError('query feature extraction changed the live retention RNG')


@torch.no_grad()
def branch_evidence(bb, stream, tail, answer_ids, *, projection_dim=32, seed=17):
    """Measure training-only gold answer CE after extracting gold-free features.

    The caller includes its intended answer termination token in ``answer_ids``.
    Mean CE covers exactly those supplied answer tokens, including that token,
    with no prompt-token loss. Features and teacher forcing use different forks;
    neither the live prefix nor retention RNG may change. Gold-derived values
    must only be labels/metrics, never router input features.
    """
    _tokens(answer_ids, 'answer', maximum=512)
    # Keep this first: no teacher-forced answer may influence the feature fork.
    result = branch_features(bb, stream, tail, projection_dim=projection_dim, seed=seed)
    snapshot, rng = stream.snapshot(), stream.rng.getstate()
    cache = stream.fork()
    try:
        inputs = [*tail, *answer_ids[:-1]]
        positions = PositionCounter(stream.counter.pos).text(len(inputs), bb.device)
        hidden = bb.lm(bb.embed_ids(inputs), positions, cache)
        logits = bb.logits(hidden[:, len(tail) - 1:]).float()
        if (logits.ndim != 3 or logits.shape[:2] != (1, len(answer_ids))
                or not bool(torch.isfinite(logits).all())):
            raise ValueError('one finite full-vocabulary vector per answer token is required')
        if max(answer_ids) >= logits.shape[-1]:
            raise ValueError('answer token is outside the model vocabulary')
        target = torch.tensor(answer_ids, dtype=torch.long, device=logits.device)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target)
        if not bool(torch.isfinite(loss)):
            raise ValueError('answer mean CE must be finite')
        return {**result, 'answer_mean_ce': float(loss), 'answer_tokens': len(answer_ids),
                'question_tail_tokens': len(tail), 'live_stream_unchanged': True}
    finally:
        del cache
        stream.verify(snapshot)
        if stream.rng.getstate() != rng:
            raise RuntimeError('teacher forcing changed the live retention RNG')


def hard_route(recent_result, history_result, enabled: bool):
    """Return one branch unchanged, without inspecting a disabled history branch.

    ``history_result`` may be a lazy zero-argument callable. The disabled path
    returns the exact recent object and does not call, copy, blend or mutate
    either branch. Independent recent weights/prefixes are caller obligations.
    """
    if type(enabled) is not bool:
        raise ValueError('enabled must be boolean')
    if not enabled:
        return recent_result
    return history_result() if callable(history_result) else history_result
