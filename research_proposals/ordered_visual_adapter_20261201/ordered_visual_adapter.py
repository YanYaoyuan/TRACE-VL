"""Draft dense-feature value adapter. No model construction or execution at import.

QA-trained candidate, not an established method or an accuracy claim. Inputs are
already frozen native features; no question, timestamps, cache or writer enters.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class OrderedVisualAdapter(nn.Module):
    dense_input = True
    allow_empty_history = True
    requires_times = False

    def __init__(self, hidden: int, *, kind="ordered", rank=32):
        super().__init__()
        if type(hidden) is not int or hidden < 1 or rank != 32 or type(rank) is not int:
            raise ValueError("positive hidden width and fixed rank32 required")
        if kind not in ("ordered", "symmetric"):
            raise ValueError("kind must be ordered or symmetric")
        self.hidden, self.rank, self.kind = hidden, rank, kind
        self.eps = 1e-6
        self.down = nn.Linear(hidden, rank, bias=False, dtype=torch.float32)
        self.up = nn.Linear(rank, hidden, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.up.weight)

    def architecture_config(self):
        return {"architecture": "dense-ordered-value-adapter-draft-v1", "kind": self.kind,
                "rank": self.rank, "hidden": self.hidden, "parameter_dtype": "float32",
                "added_parameters": 2 * self.hidden * self.rank, "pool_grid": [4, 4],
                "recent_dense_steps": 2, "first_history_unchanged": True,
                "allow_empty_history": True, "new_tokens": 0, "new_positions": 0,
                "requires_times": False, "question_conditioned": False,
                "vision_backprop": False, "carried_state": False,
                "input": "frozen dense native merged visual features",
                "output": "supplied pooled baseline plus exact nonoverlapping-bin residual means",
                "initialization": "default down; exact zero up", "novelty_or_benefit_established": False}

    def zero_link(self):
        # Indexing retains a complete zero gradient tensor for both Parameters
        # without an overflow-prone sum of potentially large finite weights.
        return self.down.weight.flatten()[0] * 0 + self.up.weight.flatten()[0] * 0

    def _validate(self, dense, spatial, target, pooled):
        if (not isinstance(dense, torch.Tensor) or dense.ndim != 4
                or not torch.is_floating_point(dense) or dense.shape[0] < 2):
            raise ValueError("dense features must be floating [K,H,W,D], K>=2")
        if (not isinstance(spatial, (tuple, list)) or len(spatial) != 2
                or any(type(value) is not int or value < 1 for value in spatial)
                or tuple(dense.shape[1:3]) != tuple(spatial) or dense.shape[-1] != self.hidden):
            raise ValueError("dense spatial/hidden layout differs")
        if not isinstance(target, (tuple, list)) or tuple(target) != (4, 4) or min(spatial) < 4:
            raise ValueError("exact grid4x4 must fit the merged spatial grid")
        if (not isinstance(pooled, torch.Tensor) or pooled.shape != (len(dense), 16, self.hidden)
                or not torch.is_floating_point(pooled) or pooled.dtype != dense.dtype
                or pooled.device != dense.device or self.down.weight.device != dense.device):
            raise ValueError("supplied pooled baseline shape/dtype/device differs")
        if dense.requires_grad or pooled.requires_grad:
            raise ValueError("native visual features and supplied baseline must be frozen")
        if any(value.dtype != torch.float32 for value in self.parameters()):
            raise ValueError("adapter parameters must remain FP32")
        if (not bool(torch.isfinite(dense).all() & torch.isfinite(pooled).all())
                or any(not bool(torch.isfinite(value).all()) for value in self.parameters())):
            raise ValueError("nonfinite adapter input or parameter")

    def forward(self, dense, spatial, target, pooled):
        self._validate(dense, spatial, target, pooled)
        history = len(dense) - 2
        if history < 2:
            # K2 has no history, K3 has only its unchanged first history block.
            # The versioned native.prefix guard must explicitly opt in to K2.
            return pooled + self.zero_link().to(pooled.dtype)
        # Exclude recent blocks before any projection; no later block can
        # affect an earlier historical output. First history has no predecessor.
        current, previous = dense[1:history].float(), dense[:history - 1].float()
        with torch.autocast(device_type=dense.device.type, enabled=False):
            signal = (current - previous if self.kind == "ordered" else current + previous) / math.sqrt(2.)
            signal = signal * torch.rsqrt(signal.square().mean(-1, keepdim=True) + self.eps)
            residual = self.up(F.gelu(self.down(signal)))
            # Match qa.grid_pool integer boundaries, not adaptive_avg_pool2d.
            height, width = spatial
            bins = []
            for row in range(4):
                lo_r, hi_r = row * height // 4, (row + 1) * height // 4
                for col in range(4):
                    lo_c, hi_c = col * width // 4, (col + 1) * width // 4
                    bins.append(residual[:, lo_r:hi_r, lo_c:hi_c].mean((1, 2)))
            correction = torch.stack(bins, dim=1)
            historical = pooled[1:history].float() + correction
        # Bypass tokens are copied without a lower/higher precision round trip.
        result = torch.cat((pooled[:1], historical.to(pooled.dtype), pooled[history:]), dim=0)
        if not bool(torch.isfinite(result).all()):
            raise ValueError("nonfinite adapter output")
        return result


def build_adapter(hidden, kind, *, device="cpu"):
    """Preserve FP32 parameter storage; never call .to(backbone.dtype)."""
    return OrderedVisualAdapter(hidden, kind=kind, rank=32).to(device=device)
