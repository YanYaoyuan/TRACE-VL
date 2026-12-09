"""Question-blind writer trained by explicit TRAIN counterfactual utilities.

The scorer sees observed native visual tokens only. It has no question, answer,
timestamp, age or future-frame input. Hard token selection does NOT supply a QA
gradient to this scorer: train its scores with the utility loss below instead.
This experimental module is not imported by an existing model or trainer.

Teacher labels are SIGNED NLL(remove region) - NLL(reference). A negative value
means removal helped; it is neither clipped nor silently turned into saliency.
These labels differ from detail_budget.source_balanced_tail_excess, which is a
nonnegative student-versus-teacher QA risk rather than a region-retention value.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


def _grid(grid, count, *, minimum=1):
    if (not isinstance(grid, (tuple, list)) or len(grid) != 2
            or any(type(n) is not int or n < minimum for n in grid)
            or grid[0] * grid[1] != count):
        raise ValueError("grid must match the positive native row-major token geometry")
    return tuple(grid)


def aggregate_region_scores(native_scores, grid, *, region_grid=(4, 4)):
    """Mean native scores in the same nonoverlapping integer bins as grid_pool.

    This matches REGION-removal supervision. Such labels do not independently
    identify the utility of every patch inside a region. No questions are pooled
    here: all scores belong to one observed visual step.
    """
    if (native_scores.ndim != 1 or not native_scores.is_floating_point()
            or not bool(torch.isfinite(native_scores).all())):
        raise ValueError("finite one-dimensional native scores required")
    h, w = _grid(grid, native_scores.numel())
    if (not isinstance(region_grid, (tuple, list)) or len(region_grid) != 2
            or any(type(n) is not int or n < 1 for n in region_grid)
            or region_grid[0] > h or region_grid[1] > w):
        raise ValueError("region bins must fit the native visual grid")
    rows, cols = region_grid
    image = native_scores.reshape(h, w)
    return torch.stack([
        image[r*h//rows:(r+1)*h//rows, c*w//cols:(c+1)*w//cols].mean()
        for r in range(rows) for c in range(cols)
    ])


class QueryBlindDetailWriter(nn.Module):
    """Native patch scorer: feature LN -> projection -> GELU -> LN -> score.

    Feature and projected-feature scales are normalized separately. Scores are
    signed, unconstrained retention utilities, not calibrated probabilities.
    forward(tokens, grid) returns [H*W] scores suitable for a future explicit
    external_scores selector API. Geometry is validated but is not an age prior.
    """

    def __init__(self, hidden_size: int, projection_size: int = 128):
        super().__init__()
        if (type(hidden_size) is not int or hidden_size < 2
                or type(projection_size) is not int or projection_size < 2):
            raise ValueError("feature and projection dimensions must be integers >=2")
        self.hidden_size = hidden_size
        self.feature_norm = nn.LayerNorm(hidden_size)
        self.projection = nn.Linear(hidden_size, projection_size)
        self.activation = nn.GELU()
        self.projection_norm = nn.LayerNorm(projection_size)
        self.score = nn.Linear(projection_size, 1)

    def forward(self, tokens, grid):
        if (tokens.ndim != 2 or tokens.shape[1] != self.hidden_size
                or not tokens.is_floating_point() or not bool(torch.isfinite(tokens).all())):
            raise ValueError("finite native visual tokens [H*W,hidden_size] required")
        _grid(grid, tokens.shape[0])
        if tokens.device != self.feature_norm.weight.device:
            raise ValueError("writer and native features must be on the same device")
        # A small FP32 writer can consume the frozen tower's BF16 features.
        value = self.feature_norm(tokens.to(self.feature_norm.weight.dtype))
        value = self.projection_norm(self.activation(self.projection(value)))
        result = self.score(value).squeeze(-1)
        if not bool(torch.isfinite(result).all()):
            raise RuntimeError("nonfinite visual retention score")
        return result

    def region_scores(self, tokens, grid, *, region_grid=(4, 4)):
        return aggregate_region_scores(self(tokens, grid), grid, region_grid=region_grid)


def _ids(values, count, label):
    if (isinstance(values, (str, bytes)) or not isinstance(values, Sequence)
            or len(values) != count
            or any(not isinstance(value, str) or not value.strip() for value in values)):
        raise ValueError("aligned nonempty string " + label + " required")
    return tuple(values)


def observation_group_tail_targets(remove_region_excess_nll, exact_observation_ids,
                                   question_ids, *, split, tail_fraction=0.5,
                                   aggregation="upper_tail"):
    """Detached signed per-region utility for ONE repeated TRAIN observation.

    Input [questions,cells] must already equal NLL(remove)-NLL(reference), with
    each question's own unchanged reference. Never pass source_group as an exact
    observation identity: source bytes, cutoff, actual frames and preprocessing
    must all be identical. The caller authenticates those IDs and teacher/data
    provenance; this function verifies alignment, a reused observation and unique
    questions. It cannot authenticate a falsely assigned observation ID.

    upper_tail uses exact empirical mass: sort each cell descending; mass=Q*tau;
    sum the first floor(mass) values plus the fractional next value, then divide
    by mass. For Q=3,tau=.5 it uses top1 + half of the next, NOT the top2 mean.
    aggregation='mean' is the matched writer-architecture control. Both paths
    detach teacher inputs and preserve negative values; no clipping is applied.
    """
    if split != "train":
        raise ValueError("counterfactual writer labels must come from TRAIN only")
    value = remove_region_excess_nll
    if (value.ndim != 2 or value.shape[0] < 2 or value.shape[1] < 1
            or not value.is_floating_point() or not bool(torch.isfinite(value).all())):
        raise ValueError("finite signed [>=2 distinct questions,>=1 regions] labels required")
    observations = _ids(exact_observation_ids, value.shape[0], "exact observation IDs")
    questions = _ids(question_ids, value.shape[0], "question IDs")
    if len(set(questions)) != len(questions):
        raise ValueError("duplicate question IDs cannot supply repeated-observation supervision")
    if len(set(observations)) != 1:
        raise ValueError("a teacher group cannot mix exact observations or query cutoffs")
    if (type(tail_fraction) not in (int, float) or not math.isfinite(tail_fraction)
            or not 0 < tail_fraction <= 1):
        raise ValueError("tail_fraction must be finite and in (0,1]")
    if aggregation not in ("upper_tail", "mean"):
        raise ValueError("explicit upper_tail or mean utility target required")
    # Sorting also makes accumulation order independent of question permutation.
    ordered = value.detach().float().sort(dim=0, descending=True).values
    mass = float(len(questions)) if aggregation == "mean" else len(questions)*tail_fraction
    whole = int(math.floor(mass))
    total = ordered[:whole].sum(dim=0)
    if whole < len(questions):
        total = total + (mass-whole)*ordered[whole]
    target = (total/mass).detach()
    if not bool(torch.isfinite(target).all()):
        raise ValueError("nonfinite aggregated counterfactual region utility")
    return target


def detail_writer_loss(scores, utility_targets, *, kind="huber", huber_delta=1.0,
                       ranking_temperature=1.0, tie_tolerance=1e-6):
    """Explicit supervised loss; no hard-top-k or hidden QA-gradient estimator.

    Accept [cells] or [observations,cells]. Each observation has equal weight.
    Huber learns signed absolute utility. centered_ranking learns ordering from
    non-tied target pairs, weighted by their absolute utility separation and
    normalized separately within each observation. Constant target rows return
    graph-connected zero. Ranking cannot identify an additive score bias.
    Targets are always detached, even when supplied by a differentiable teacher.
    """
    if (scores.ndim not in (1, 2) or scores.numel() == 0
            or utility_targets.shape != scores.shape
            or not scores.is_floating_point() or not utility_targets.is_floating_point()
            or not bool(torch.isfinite(scores).all())
            or not bool(torch.isfinite(utility_targets).all())):
        raise ValueError("aligned finite floating writer scores and utility targets required")
    if kind not in ("huber", "centered_ranking"):
        raise ValueError("writer loss must be huber or centered_ranking")
    for name, number in (("huber_delta", huber_delta), ("ranking_temperature", ranking_temperature)):
        if type(number) not in (int, float) or not math.isfinite(number) or number <= 0:
            raise ValueError(name + " must be finite and positive")
    if (type(tie_tolerance) not in (int, float) or not math.isfinite(tie_tolerance)
            or tie_tolerance < 0):
        raise ValueError("tie_tolerance must be finite and nonnegative")
    predicted = scores.float()
    targets = utility_targets.detach().to(device=scores.device, dtype=torch.float32)
    if kind == "huber":
        loss = F.huber_loss(predicted, targets, delta=float(huber_delta), reduction="mean")
    else:
        predicted = predicted.reshape(-1, predicted.shape[-1])
        targets = targets.reshape_as(predicted)
        predicted = predicted - predicted.mean(dim=-1, keepdim=True)
        targets = targets - targets.mean(dim=-1, keepdim=True)
        left, right = torch.triu_indices(predicted.shape[-1], predicted.shape[-1], offset=1,
                                        device=predicted.device)
        difference = targets[:, left] - targets[:, right]
        weight = torch.where(difference.abs() > tie_tolerance, difference.abs(), 0.)
        margin = difference.sign() * (predicted[:, left] - predicted[:, right])
        penalties = F.softplus(-margin/float(ranking_temperature))
        denominator = weight.sum(dim=-1)
        loss = ((weight*penalties).sum(dim=-1)/denominator.clamp_min(1e-12)).mean()
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("nonfinite supervised writer loss")
    return loss
