"""Question-time temporal evidence reads; no LM hooks, writer or mutable cache.

All modes share exactly the same active parameter layout. ``pair`` and
``marginal`` use the same joint addressing and unary marginals, differing only
in the interaction expectation. ``unary`` uses independent role attentions and
their projected-value product, with a per-block nonlinear addressing term that
uses the same relation projections rather than carrying idle parameters.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def signed_time_features(delta, scale=60.):
    """Bounded physical-second features: signed direction and log magnitude.

    Float64 subtraction by the caller preserves intervals when the source clock
    has a large offset. Each component is bounded by1/sqrt(2), so the vector
    norm is at most1. This does not normalize away interval magnitude.
    """
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError('time scale must be finite and positive')
    value = delta / scale
    magnitude = torch.log1p(value.abs())
    return torch.stack((value.tanh(), magnitude / (1 + magnitude)), -1) / math.sqrt(2)


def interaction_moments(probabilities, values_a, values_b, *, alpha=None, beta=None):
    """Joint and marginal-product moments on the same Cartesian support.

    This computes an uncentered interaction. Their difference is a mechanism
    audit, not the selected model output: a correct point-mass pair has zero
    connected difference while its uncentered relation can remain nonzero.
    """
    alpha = probabilities.sum(-1) if alpha is None else alpha
    beta = probabilities.sum(-2) if beta is None else beta
    joint = ((probabilities @ values_b) * values_a).sum(1)
    marginal = (torch.einsum('qm,qmd->qd', alpha, values_a)
                * torch.einsum('qm,qmd->qd', beta, values_b))
    return joint, marginal


class TemporalRelationAdapter(nn.Module):
    """Return an additive residual for selected LM queries [Q,D].

    Bank [M,R,D] holds immutable appearance regions. Times are one physical
    block midpoint each, with M<=66 by default (64history+2recent). Every bank
    entry must already be available at cutoff. Bank order may be arbitrary;
    duplicate times are rejected. All Cartesian pairs, including diagonal, are
    retained. Fewer than two blocks disables the entire adapter without padding.

    The parent owns LM integration and adds/scatters the returned residual only
    at assistant prediction positions. This module never modifies its inputs.
    Keep parameters FP32 in normal mixed-precision LM use; residual dtype follows
    queries. The output projection is zero initialized, so inner gradients are
    expected to become nonzero only after its first optimizer update.
    """

    modes = ('pair', 'marginal', 'unary')

    def __init__(self, hidden, width=256, mode='pair', max_blocks=66, time_scale=60.):
        super().__init__()
        if (type(hidden) is not int or hidden < 2 or type(width) is not int or width < 2
                or type(max_blocks) is not int or max_blocks < 2):
            raise ValueError('hidden/width/max_blocks must be integer dimensions >=2')
        if mode not in self.modes:
            raise ValueError('unknown temporal relation mode')
        if type(time_scale) not in (int, float) or not math.isfinite(time_scale) or time_scale <= 0:
            raise ValueError('time scale must be finite and positive')
        self.hidden, self.width = hidden, width
        self.mode, self.max_blocks, self.time_scale = mode, max_blocks, float(time_scale)
        self.query_norm, self.bank_norm = nn.LayerNorm(hidden), nn.LayerNorm(hidden)
        self.query_down = nn.Linear(hidden, width, bias=False)
        self.bank_down = nn.Linear(hidden, width, bias=False)
        self.query_a = nn.Linear(width, width, bias=False)
        self.query_b = nn.Linear(width, width, bias=False)
        self.query_relation = nn.Linear(width, width, bias=False)
        self.query_time = nn.Linear(width, 4, bias=False)
        self.key_a = nn.Linear(width, width, bias=False)
        self.key_b = nn.Linear(width, width, bias=False)
        self.relation_a = nn.Linear(width, width, bias=False)
        self.relation_b = nn.Linear(width, width, bias=False)
        self.value_a = nn.Linear(width, width, bias=False)
        self.value_b = nn.Linear(width, width, bias=False)
        self.interaction_a = nn.Linear(width, width, bias=False)
        self.interaction_b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(3 * width, hidden, bias=False)
        nn.init.zeros_(self.out.weight)

    def _inputs(self, queries, bank, times, cutoff):
        if (not isinstance(queries, torch.Tensor) or queries.ndim != 2
                or queries.shape[-1] != self.hidden or not torch.is_floating_point(queries)):
            raise ValueError('queries must be a floating [Q,hidden] tensor')
        if (not isinstance(bank, torch.Tensor) or bank.ndim != 3
                or bank.shape[-1] != self.hidden or bank.shape[1] < 1
                or len(bank) > self.max_blocks or not torch.is_floating_point(bank)):
            raise ValueError('bank must be floating [M,R,hidden] within the block bound')
        if queries.device != bank.device or queries.device != self.out.weight.device:
            raise ValueError('queries, bank and adapter must share a device')
        if not bool(torch.isfinite(queries).all() & torch.isfinite(bank).all()):
            raise ValueError('queries and bank must be finite')
        if type(cutoff) not in (int, float) or not math.isfinite(cutoff) or cutoff < 0:
            raise ValueError('cutoff must be a finite nonnegative physical time')
        time = torch.as_tensor(times, dtype=torch.float64, device=bank.device)
        if (time.ndim != 1 or len(time) != len(bank) or not bool(torch.isfinite(time).all())
                or bool(((time < 0) | (time > cutoff)).any())):
            raise ValueError('one finite causal physical time <=cutoff is required per bank block')
        if len(time) != len(torch.unique(time)):
            raise ValueError('bank block times must be distinct')
        if self.mode not in self.modes:
            raise ValueError('unknown temporal relation mode')
        return time

    def forward(self, queries, bank, times, cutoff, *, return_audit=False):
        time = self._inputs(queries, bank, times, cutoff)
        if type(return_audit) is not bool:
            raise ValueError('return_audit must be boolean')
        count, blocks = len(queries), len(bank)
        if blocks < 2 or count == 0:
            delta = torch.zeros_like(queries)
            if return_audit:
                return delta, {'active': False, 'mode': self.mode, 'blocks': blocks,
                               'joint_probabilities': queries.new_zeros((count, blocks, blocks))}
            return delta
        dtype = self.out.weight.dtype
        q = self.query_down(self.query_norm(queries.to(dtype)))
        regions = self.bank_down(self.bank_norm(bank.to(dtype)))
        # Pair addressing uses block summaries BEFORE question-conditioned
        # spatial-role value reads. No region-level quadratic pair expansion.
        keys_a, keys_b = self.key_a(regions), self.key_b(regions)
        summary_a, summary_b = keys_a.mean(1), keys_b.mean(1)
        qa = F.normalize(self.query_a(q), dim=-1)
        qb = F.normalize(self.query_b(q), dim=-1)
        qr = F.normalize(self.query_relation(q), dim=-1)
        ta, tb = self.query_time(q).split(2, dim=-1)
        ta, tb = F.normalize(ta, dim=-1), F.normalize(tb, dim=-1)
        ka, kb = F.normalize(summary_a, dim=-1), F.normalize(summary_b, dim=-1)
        ra = F.normalize(self.relation_a(summary_a), dim=-1)
        rb = F.normalize(self.relation_b(summary_b), dim=-1)
        scale = math.sqrt(self.width)
        logits_a, logits_b = scale * (qa @ ka.T), scale * (qb @ kb.T)
        if self.mode == 'unary':
            # A strong independent-read baseline: nonlinear content addressing,
            # two role-specific spatial reads, time and an active product FFN.
            self_relation = F.normalize(ra * rb, dim=-1)
            relation_logits = scale * (qr @ self_relation.T)
            age = signed_time_features(time - cutoff, self.time_scale).to(dtype)
            time_a, time_b = ta @ age.T, tb @ age.T
            content_a = (logits_a + relation_logits) / math.sqrt(2)
            content_b = (logits_b + relation_logits) / math.sqrt(2)
            alpha = (content_a + time_a).softmax(-1)
            beta = (content_b + time_b).softmax(-1)
            probabilities = alpha[:, :, None] * beta[:, None, :]
            content_logits = content_a[:, :, None] + content_b[:, None, :]
            time_logits = time_a[:, :, None] + time_b[:, None, :]
        else:
            pair_key = F.normalize(ra[:, None, :] * rb[None, :, :], dim=-1)
            relation_logits = scale * torch.einsum('qd,ijd->qij', qr, pair_key)
            content_logits = (logits_a[:, :, None] + logits_b[:, None, :] + relation_logits) / math.sqrt(3)
            intervals = signed_time_features(time[None, :] - time[:, None], self.time_scale).to(dtype)
            time_logits = torch.einsum('qd,ijd->qij', F.normalize(tb - ta, dim=-1), intervals)
            probabilities = (content_logits + time_logits).flatten(1).softmax(-1).reshape(count, blocks, blocks)
            alpha, beta = probabilities.sum(-1), probabilities.sum(-2)
        spatial_a = (scale * torch.einsum('qd,mrd->qmr', qa, F.normalize(keys_a, dim=-1))).softmax(-1)
        spatial_b = (scale * torch.einsum('qd,mrd->qmr', qb, F.normalize(keys_b, dim=-1))).softmax(-1)
        values_a = torch.einsum('qmr,mrd->qmd', spatial_a, self.value_a(regions))
        values_b = torch.einsum('qmr,mrd->qmd', spatial_b, self.value_b(regions))
        unary_a = torch.einsum('qm,qmd->qd', alpha, values_a)
        unary_b = torch.einsum('qm,qmd->qd', beta, values_b)
        interaction_a = F.layer_norm(self.interaction_a(values_a), (self.width,))
        interaction_b = F.layer_norm(self.interaction_b(values_b), (self.width,))
        joint, marginal = interaction_moments(probabilities, interaction_a, interaction_b,
                                              alpha=alpha, beta=beta)
        interaction = joint if self.mode == 'pair' else marginal
        delta = self.out(torch.cat((unary_a, unary_b, interaction), -1)).to(queries.dtype)
        if not return_audit:
            return delta
        tiny = torch.finfo(probabilities.dtype).tiny
        audit = {'active': True, 'mode': self.mode, 'blocks': blocks,
                 'joint_probabilities': probabilities, 'marginal_a': alpha, 'marginal_b': beta,
                 'spatial_a': spatial_a, 'spatial_b': spatial_b,
                 'unary_a': unary_a, 'unary_b': unary_b,
                 'interaction_values_a': interaction_a, 'interaction_values_b': interaction_b,
                 'interaction_joint': joint, 'interaction_marginal': marginal, 'interaction_used': interaction,
                 'connected_interaction': joint - marginal,
                 'content_logits': content_logits, 'time_logits': time_logits,
                 'content_logit_rms': content_logits.square().mean((-2, -1)).sqrt(),
                 'time_logit_rms': time_logits.square().mean((-2, -1)).sqrt(),
                 'diagonal_mass': probabilities.diagonal(dim1=-2, dim2=-1).sum(-1),
                 'pair_entropy': -(probabilities * probabilities.clamp_min(tiny).log()).sum((-2, -1))
                                 / math.log(blocks * blocks)}
        return delta, audit
