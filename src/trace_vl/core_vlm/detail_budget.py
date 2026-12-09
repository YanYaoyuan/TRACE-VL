"""Mechanics for a prospective task-risk constrained visual compressor.

The hard selectors below are CONTROLS, not a novel trained compressor. Their
indices have no score gradient; a learned writer needs explicit TRAIN-only
supervision. No existing model path imports this experimental module.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .qa import grid_pool


@dataclass
class DetailSelection:
    tokens: torch.Tensor
    rows: torch.Tensor
    cols: torch.Tensor
    is_detail: torch.Tensor
    source_indices: torch.Tensor


def detail_budget_pool(tokens, grid, *, policy="residual", seed=17):
    """Exactly4coverage means+12native patches, with native spatial indices.

    Each4x4 cell contributes at most one detail. Scores use spatial information
    in THIS observed step only: no future frames, question, answer, or timestamp
    preference. Random uses a private CPU generator and never mutates global RNG.
    Reconstructed residual is a heuristic control, not answer-value supervision.
    """
    h, w = grid
    if (type(h) is not int or type(w) is not int or min(h, w) < 4
            or tokens.ndim != 2 or tokens.shape[0] != h*w):
        raise ValueError("Expected a floating[H*W,D] grid with H,W>=4")
    if not tokens.is_floating_point() or not torch.isfinite(tokens).all():
        raise ValueError("Finite floating visual features required")
    if policy not in {"residual", "random"}:
        raise ValueError("Control policy must be residual or random")
    if h*w == 16:
        indices = torch.arange(16, device=tokens.device)
        return DetailSelection(tokens, indices//w, indices%w,
                               torch.ones(16, dtype=torch.bool, device=tokens.device), indices)
    anchors, ar, ac = grid_pool(tokens, grid, (2, 2))
    anchor_indices = ar*w+ac
    scores = torch.full((h*w,), -torch.inf, device=tokens.device)
    image = tokens.detach().float().reshape(h, w, -1)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for row in range(4):
        r0, r1 = row*h//4, (row+1)*h//4
        for col in range(4):
            c0, c1 = col*w//4, (col+1)*w//4
            block = image[r0:r1, c0:c1]
            if policy == "residual":
                values = (F.normalize(block, dim=-1)
                          - F.normalize(block.mean((0, 1)), dim=-1)).square().sum(-1)
            else:
                values = torch.rand(block.shape[:2], generator=generator).to(tokens.device)
            indices = (torch.arange(r0, r1, device=tokens.device)[:, None]*w
                       + torch.arange(c0, c1, device=tokens.device)[None, :])
            values = values.masked_fill(torch.isin(indices, anchor_indices), -torch.inf)
            # Stable ties keep the earliest original row-major patch.
            k = torch.argmax(values.flatten())
            index = indices.flatten()[k]
            scores[index] = values.flatten()[k]
    candidates = torch.argsort(scores, descending=True, stable=True)[:12]
    if not torch.isfinite(scores[candidates]).all():
        raise ValueError("Not enough distinct cells outside coverage-anchor coordinates")
    indices = torch.cat([anchor_indices, candidates])
    order = torch.argsort(indices, stable=True)
    packed = torch.cat([anchors, tokens[candidates]], dim=0)[order]
    flags = torch.cat([torch.zeros(4, dtype=torch.bool, device=tokens.device),
                       torch.ones(12, dtype=torch.bool, device=tokens.device)])[order]
    indices = indices[order]
    return DetailSelection(packed, indices//w, indices%w, flags, indices)


def source_balanced_tail_excess(student_nll, teacher_nll, observation_groups,
                                *, tail_fraction=0.25):
    """Equal-observation-group CVaR of nonnegative compression excess NLL.

    Groups MUST denote the identical observed video prefix, cutoff and sample
    positions, not merely video/source. Every group must contain>=2distinct TRAIN
    questions; the caller must verify IDs and that split. Teacher is detached.
    This mathematical loss is not proof of a working writer or originality.
    """
    if (student_nll.ndim != 1 or teacher_nll.shape != student_nll.shape
            or len(observation_groups) != len(student_nll) or not len(student_nll)):
        raise ValueError("Aligned nonempty1D per-question NLL and groups required")
    if not math.isfinite(tail_fraction) or not 0 < tail_fraction <= 1:
        raise ValueError("tail_fraction must be in(0,1]")
    if not torch.isfinite(student_nll).all() or not torch.isfinite(teacher_nll).all():
        raise ValueError("Finite student and teacher NLL required")
    members = defaultdict(list)
    for i, group in enumerate(observation_groups):
        members[group].append(i)
    if any(len(indices) < 2 for indices in members.values()):
        raise ValueError("Single-question groups cannot identify cross-question tail risk")
    excess = (student_nll-teacher_nll.detach()).clamp_min(0)
    risks = []
    for indices in members.values():
        values = excess[indices].sort(descending=True).values
        mass = tail_fraction*len(indices)
        full = int(math.floor(mass))
        # Fractional boundary gives exact empirical upper-tail mass, even n=3.
        total = values[:full].sum()
        if full < len(values):
            total = total+(mass-full)*values[full]
        risks.append(total/mass)
    return torch.stack(risks).mean()
