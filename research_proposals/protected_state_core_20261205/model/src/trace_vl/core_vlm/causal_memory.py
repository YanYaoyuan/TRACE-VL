"""Causal correspondence memory for appearance-anchored visual compression.

The state belongs to the visual compressor, not the language-model KV/GDN
cache. A block is emitted using only its current patches and earlier visual
state. The caller may keep those outputs in a bounded bank and retain dense
recent observations separately before a single language-model prefill.

Training unrolls the state inside the supplied window without detaching it.
This is not a claim of full backpropagation through an arbitrarily long stream.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .qa import grid_pool


@dataclass(frozen=True)
class VisualMemoryState:
    """Caller-owned, fixed-size state; reset it at every new source."""

    memory: torch.Tensor
    time: float
    grid: tuple[int, int]
    target: tuple[int, int]

    @property
    def bytes(self):
        return self.memory.numel() * self.memory.element_size()


def _grid(value, name):
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or any(type(n) is not int or n < 1 for n in value)):
        raise ValueError(f'{name} must contain two positive integers')
    return tuple(value)


def _time(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError('block time must be a finite nonnegative number')
    return float(value)


class CausalCorrespondenceMemoryPool(nn.Module):
    """Transport prior region values and encode their signed visual innovation.

    For each current region, queries attend over *all* previous region states.
    The resulting transported values predict the current patch appearance in
    a compact feature space. Nonlinear residual scores pool current patches;
    the transported state and signed innovation also enter an anchored output
    residual. A GRU updates aligned state for the next block.

    Zero-initialized score/output projections make the initial emitted tokens
    exactly the supplied fixed grid-pooling baseline. Inner state paths start
    receiving answer gradients after those projections' first updates.
    """

    dense_input = True
    requires_times = True

    def __init__(self, hidden: int, width: int = 96):
        super().__init__()
        if type(hidden) is not int or hidden < 2 or type(width) is not int or width < 2:
            raise ValueError('hidden and memory width must be positive integer dimensions >=2')
        self.hidden, self.width = hidden, width
        self.norm = nn.LayerNorm(hidden)
        self.appearance = nn.Linear(hidden, width, bias=False)
        self.state_norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.predict = nn.Linear(width, width, bias=False)
        self.score = nn.Linear(width, 1, bias=False)
        self.up = nn.Linear(2 * width, hidden, bias=False)
        self.update = nn.GRUCell(2 * width + 1, width)
        # The initial decay rate is 0.01/second; QA may adapt every channel.
        self.log_decay = nn.Parameter(torch.full((width,), math.log(math.expm1(.01))))
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.up.weight)

    def _patches(self, dense, grid, target):
        height, width = grid
        rows, cols = target
        regions = [dense[y * height // rows:(y + 1) * height // rows,
                         x * width // cols:(x + 1) * width // cols].reshape(-1, self.hidden)
                   for y in range(rows) for x in range(cols)]
        lengths = [len(region) for region in regions]
        widest = max(lengths)
        patches = torch.stack([F.pad(region, (0, 0, 0, widest - length))
                               for region, length in zip(regions, lengths, strict=True)])
        valid = torch.arange(widest, device=dense.device)[None] < torch.tensor(
            lengths, device=dense.device)[:, None]
        return patches, valid

    def _state(self, state, regions, grid, target, time, dense, *, validate):
        if state is None:
            return dense.new_zeros((regions, self.width)), 0.
        if validate and (not isinstance(state, VisualMemoryState) or state.grid != grid or state.target != target
                or not isinstance(state.memory, torch.Tensor)
                or tuple(state.memory.shape) != (regions, self.width)
                or state.memory.device != dense.device or state.memory.dtype != dense.dtype
                or not bool(torch.isfinite(state.memory).all())):
            raise ValueError('visual state must match this source/grid, memory width, device and dtype')
        previous = _time(state.time) if validate else state.time
        if time <= previous:
            raise ValueError('visual-memory block times must strictly increase')
        return state.memory, time - previous

    def step(self, dense, grid, target, time, state=None, *, baseline=None, transport=True):
        """Emit one block and return a new state without mutating the old one.

        ``transport=False`` is a diagnostic: it retains same-region old values
        rather than transporting them across regions. It does not erase memory.
        Passing ``state=None`` explicitly resets visual memory for a new source.
        Neither questions nor reference answers are accepted by this interface.
        """
        grid, target, time = _grid(grid, 'grid'), _grid(target, 'target'), _time(time)
        if any(a > b for a, b in zip(target, grid, strict=True)):
            raise ValueError('pool target must fit inside the dense grid')
        if (not isinstance(dense, torch.Tensor) or tuple(dense.shape) != (*grid, self.hidden)
                or not torch.is_floating_point(dense) or not bool(torch.isfinite(dense).all())):
            raise ValueError('one finite floating dense grid matching the hidden dimension is required')
        if type(transport) is not bool:
            raise ValueError('transport must be boolean')
        if dense.device != self.appearance.weight.device:
            raise ValueError('visual features and compressor parameters must share a device')
        if baseline is None:
            baseline = grid_pool(dense.reshape(-1, self.hidden), grid, target)[0]
        regions = target[0] * target[1]
        if (not isinstance(baseline, torch.Tensor) or tuple(baseline.shape) != (regions, self.hidden)
                or baseline.device != dense.device or not torch.is_floating_point(baseline)
                or not bool(torch.isfinite(baseline).all())):
            raise ValueError('baseline must contain one finite appearance token per region')
        return self._emit(dense, grid, target, time, state, baseline, transport,
                          validate_state=True)

    def _emit(self, dense, grid, target, time, state, baseline, transport, *, validate_state):
        """Shared compute path; a full window validates GPU inputs only once."""
        regions = target[0] * target[1]
        work = dense.to(dtype=self.appearance.weight.dtype)
        patches, valid = self._patches(work, grid, target)
        latent = self.appearance(self.norm(patches))
        mean = (latent * valid[..., None]).sum(1) / valid.sum(1)[:, None]
        previous, elapsed = self._state(state, regions, grid, target, time, work,
                                        validate=validate_state)
        decay = torch.exp(-F.softplus(self.log_decay) * elapsed)
        decayed = previous * decay
        if transport:
            queries = self.query(mean)
            keys = self.key(self.state_norm(decayed))
            correspondence = (queries @ keys.T / math.sqrt(self.width)).softmax(-1)
            aligned = correspondence @ decayed
        else:
            aligned = decayed
        prediction = self.predict(self.state_norm(aligned))
        innovation = latent - prediction[:, None, :]
        # Nonlinearity precedes the linear scorer: a shared prediction cannot
        # simply cancel from a region's softmax, as a linear common shift would.
        logits = self.score(innovation.tanh()).squeeze(-1).masked_fill(~valid, -torch.inf)
        weights = logits.softmax(-1)
        uniform = torch.zeros_like(logits).masked_fill(~valid, -torch.inf).softmax(-1)
        patch_residual = ((weights - uniform)[..., None] * patches).sum(1)
        signed_innovation = (weights[..., None] * innovation).sum(1)
        context = torch.cat((aligned, signed_innovation), dim=-1).tanh()
        # Never round a higher-precision appearance anchor merely because the
        # learned compressor uses a lower precision. Both zero residuals must
        # leave every supported baseline exactly unchanged at initialization.
        accumulation_dtype = torch.promote_types(baseline.dtype, work.dtype)
        emitted = (baseline.to(dtype=accumulation_dtype)
                   + patch_residual.to(dtype=accumulation_dtype)
                   + self.up(context).to(dtype=accumulation_dtype))
        delta = work.new_full((regions, 1), math.log1p(elapsed))
        updated = self.update(torch.cat((mean, signed_innovation, delta), dim=-1), aligned)
        next_state = VisualMemoryState(updated, time, grid, target)
        return emitted.to(dtype=baseline.dtype), next_state

    def forward(self, dense, grid, target, baseline, times, *, transport=True):
        """Unroll causal visual state with gradients throughout this window."""
        grid, target = _grid(grid, 'grid'), _grid(target, 'target')
        if any(a > b for a, b in zip(target, grid, strict=True)):
            raise ValueError('pool target must fit inside the dense grid')
        if (not isinstance(dense, torch.Tensor) or dense.ndim != 4 or len(dense) < 1
                or tuple(dense.shape[1:]) != (*grid, self.hidden)
                or not torch.is_floating_point(dense) or not bool(torch.isfinite(dense).all())):
            raise ValueError('dense input must be a nonempty [time,height,width,hidden] tensor')
        if dense.device != self.appearance.weight.device:
            raise ValueError('visual features and compressor parameters must share a device')
        if (not isinstance(baseline, torch.Tensor)
                or tuple(baseline.shape) != (len(dense), target[0] * target[1], self.hidden)
                or baseline.device != dense.device or not torch.is_floating_point(baseline)
                or not bool(torch.isfinite(baseline).all())):
            raise ValueError('one matching baseline token set is required per block')
        if type(transport) is not bool:
            raise ValueError('transport must be boolean')
        if not isinstance(times, (list, tuple)) or len(times) != len(dense):
            raise ValueError('one timestamp per visual block is required')
        times = [_time(time) for time in times]
        if any(first >= second for first, second in zip(times, times[1:])):
            raise ValueError('visual-memory block times must strictly increase')
        state, outputs = None, []
        for index, time in enumerate(times):
            # States here were created by this very unroll: repeated bool()
            # finite checks would synchronize the GPU after every tiny block.
            tokens, state = self._emit(dense[index], grid, target, time, state,
                                       baseline[index], transport, validate_state=False)
            outputs.append(tokens)
        return torch.stack(outputs)
