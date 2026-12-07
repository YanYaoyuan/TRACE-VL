"""Current-runtime frozen visual features; incompatible legacy numerics stay untouched.

Source video/PTS/prompt identities are reused. Feature tensors are lazily encoded
in this new generation and checked exactly against fresh encoding/native forward.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import os
import tempfile

import torch

from .protected_state_cache_budget import OwnedCacheBudget
from .t2_evaluate import CappedEvaluationSamples, EvaluationMedia
from .protected_state_training import digest, require


class ScaleTrainingSamples(CappedEvaluationSamples):
    def __init__(self, backbone, config, rows, run, binding):
        require(config["legacy_feature_cache_reuse"] is False,
                "fresh_current_runtime_numeric_cache_required")
        args = argparse.Namespace(**config)
        args.feature_cache = str(Path(config["feature_cache"]) / "r32-current-runtime-frozen-dense-v2"
                                 / digest(binding))
        super().__init__(backbone, args, rows, run,
                         EvaluationMedia(config["training_media_index"], args.feature_cache))
        self.budget = OwnedCacheBudget(self.root,
            int(config["feature_cache_max_gib"] * 2**30),
            int(config["feature_cache_reserve_gib"] * 2**30))
        self.persisted_writes = self.skipped_writes = self.legacy_hits = 0
        self.legacy_layout_rebuilds = self.stopped_scale_hits = 0

    def _read_or_decode(self, key):
        path = self._path(key)
        try:
            with path.open("rb") as stream:
                os.utime(stream.fileno(), None)
                self.media.get(self.groups[key][0]["video"])
                entry = torch.load(stream, map_location="cpu", weights_only=True)
        except FileNotFoundError:
            entry = None
        if entry is not None:
            require(entry.get("key") == key, "current_runtime_cache_observation_identity_differs")
            return entry, None
        # Deliberately no legacy numeric lookup: exact source/prompt agreement
        # did not establish equality to current-runtime frozen feature tensors.
        return None, self._decode(self.groups[key][0])

    def _publish(self, key, entry):
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Reserve an upper estimate before serialization; then admit the actual
        # serialized size before atomic publication. All writers/evictors share
        # this namespace lock. Legacy entries are outside this root entirely.
        def size(value):
            if isinstance(value, torch.Tensor):
                return value.untyped_storage().nbytes()
            if isinstance(value, dict):
                return sum(size(item) for item in value.values())
            if isinstance(value, (list, tuple)):
                return sum(size(item) for item in value)
            return 0
        estimate = size(entry) + (8 << 20)
        with self.budget.locked():
            if not self.budget.reserve(estimate):
                self.skipped_writes += 1
                return
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".cache-partial", delete=False) as stream:
                temporary = Path(stream.name)
            try:
                torch.save(entry, temporary)
                actual = temporary.stat().st_size
                if not self.budget.reserve(actual, additional_disk_bytes=0):
                    self.skipped_writes += 1
                    return
                os.replace(temporary, path)
                self.budget.cached_bytes += actual
                self.persisted_writes += 1
            finally:
                temporary.unlink(missing_ok=True)
