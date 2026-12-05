"""Raw greedy decoding from a caller-owned disposable native cache.

This is deterministic argmax over the full vocabulary. It deliberately does
not apply HF generation processors, penalties, sampling, or forced tokens;
those settings must be declared separately from an HF ``generate`` protocol.
"""
from __future__ import annotations

import torch

from trace_vl.v3.positions import PositionCounter


def _eos_ids(bb, supplied):
    if supplied is None:
        configuration = getattr(bb.model, 'generation_config', None)
        supplied = getattr(configuration, 'eos_token_id', None)
    if type(supplied) is int:
        supplied = [supplied]
    if (not isinstance(supplied, (list, tuple, set, frozenset)) or not supplied
            or any(type(value) is not int or value < 0 for value in supplied)):
        raise ValueError('EOS IDs must be a nonempty collection of nonnegative integers')
    return frozenset(supplied)


@torch.no_grad()
def greedy_from_cache(bb, cache, position, tail, *, max_new_tokens=16, eos_ids=None,
                      return_first_logits=False):
    """Consume a tail and generated tokens on an already forked cache.

    ``position`` is the absolute next M-RoPE position, not retained KV length.
    The caller must supply a disposable cache; the function cannot identify or
    protect a live cache supplied by mistake. The tail contains the complete
    question and assistant-generation prefix, with no reference answer.

    ``token_ids`` excludes the terminating EOS, recorded as ``stop_token_id``.
    ``predicted_tokens`` includes it. The final predicted token is not consumed
    when decoding stops. With ``return_first_logits``, return ``(result, logits)``
    where logits is a detached one-dimensional FP32 tensor on the model device.
    The ordinary result contains only JSON-serializable values.
    """
    if cache is None:
        raise ValueError('a disposable prefilled cache is required')
    if type(position) is not int or position < 0:
        raise ValueError('the absolute next position must be a nonnegative integer')
    if (not isinstance(tail, (list, tuple)) or not tail
            or any(type(token) is not int or token < 0 for token in tail)):
        raise ValueError('tail must be a nonempty list or tuple of nonnegative token IDs')
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError('max_new_tokens must be a positive integer')
    if type(return_first_logits) is not bool:
        raise ValueError('return_first_logits must be boolean')
    stops = _eos_ids(bb, eos_ids)
    counter = PositionCounter(position)
    inputs, generated = list(tail), []
    stop_token, first_logits = None, None
    for index in range(max_new_tokens):
        hidden = bb.lm(bb.embed_ids(inputs), counter.text(len(inputs), bb.device), cache)
        logits = bb.logits(hidden[:, -1:])
        if (logits.ndim != 3 or logits.shape[:2] != (1, 1) or logits.shape[-1] < 1
                or not bool(torch.isfinite(logits).all())):
            raise ValueError('one finite full-vocabulary logit vector is required')
        values = logits[0, 0].float()
        if any(token >= len(values) for token in stops):
            raise ValueError('EOS ID is outside the model vocabulary')
        if index == 0 and return_first_logits:
            first_logits = values.detach().clone()
        token = int(values.argmax().item())
        if token in stops:
            stop_token = token
            break
        generated.append(token)
        inputs = [token]
    stopped = stop_token is not None
    result = {'token_ids': generated,
              'response': bb.tokenizer.decode(generated, skip_special_tokens=True),
              'eos': stopped, 'truncated': not stopped,
              'stop_reason': 'eos' if stopped else 'max_new_tokens',
              'stop_token_id': stop_token, 'predicted_tokens': len(generated) + int(stopped),
              'max_new_tokens': max_new_tokens}
    return (result, first_logits) if return_first_logits else result
