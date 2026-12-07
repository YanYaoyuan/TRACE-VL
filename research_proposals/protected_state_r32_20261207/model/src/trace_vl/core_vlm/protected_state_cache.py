"""Cold-safe expanded TRAIN cache with read-only authenticated parent reuse.

The frozen visual producer is unchanged. New observations live in a separate
release-bound namespace. Exact old observations may read the original parent
namespace; no trained feature, state, or gate output is ever cached.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import os
import tempfile

import torch

from .data import read_split
from .feature_cache import observation_id
from .protected_state_cache_budget import OwnedCacheBudget
from .qa import question_and_answer
from .t2_evaluate import CappedEvaluationSamples, EvaluationMedia
from .protected_state_training import (FEATURE_CACHE, OLD_CACHE_POLICY, digest,
                                       parent_training, require, sha)


def observation_descriptor(row):
    """Compare the actual source/window, independently of added provenance."""
    return digest([str(Path(row["video"]).resolve()), row.get("observation", {}),
                   row.get("query_time"), row.get("protocol")])


class ScaleTrainingSamples(CappedEvaluationSamples):
    def __init__(self, backbone, config, rows, run, binding):
        args = argparse.Namespace(**config)
        args.feature_cache = str(Path(config["feature_cache"]) / "r32-frozen-dense-v1"
                                 / digest(binding))
        super().__init__(backbone, args, rows, run,
                         EvaluationMedia(config["training_media_index"], args.feature_cache))
        parent, _ = parent_training()
        require(sha(parent["config"]["manifest"]) == parent["manifest_sha256"],
                "legacy_cache_parent_TRAIN_manifest_changed")
        old_rows = read_split(Path(parent["config"]["manifest"]), "train")
        require(set(parent["ids"]) == {row["id"] for row in old_rows}
                and len(parent["ids"]) == len(old_rows),
                "legacy_cache_parent_TRAIN_population_changed")
        self.old_rows = {row["id"]: row for row in old_rows}
        self.old_by_observation = defaultdict(list)
        for row in old_rows:
            self.old_by_observation[observation_descriptor(row)].append(row)
        old_args = argparse.Namespace(**parent["config"])
        old_args.feature_cache = str(Path(config.get("legacy_feature_cache", FEATURE_CACHE))
                                     / OLD_CACHE_POLICY / digest(binding["parent_visual_cache_binding"]))
        old_args.native_check = False
        # Use the old RUN identity, never the expanded manifest, for lookup.
        # This helper is lookup-only: no second full PTS/media index is loaded.
        # All qualification/decode work uses the expanded index above.
        self.legacy = CappedEvaluationSamples(backbone, old_args, old_rows, parent, media=None)
        self.old_videos = parent["videos"]
        self.stopped_scale = None
        stopped_root = Path("/data/yyy/tracevl-runs/protected-state-scale20k-20261207-001")
        stopped_path = stopped_root / "train/capacity/run.json"
        if stopped_path.is_file():
            import json
            stopped = json.loads(stopped_path.read_text())
            require(stopped.get("id") == digest({k: v for k, v in stopped.items() if k != "id"})
                    and stopped.get("protocol") == "protected-state-scale20k-paired-joint-QA-v1",
                    "stopped_scale_cache_run_identity_changed")
            if stopped.get("manifest_sha256") == run["manifest_sha256"]:
                require(stopped["ids"] == run["ids"] and stopped["videos"] == run["videos"]
                        and stopped["model"] == run["model"] and stopped["torch"] == run["torch"]
                        and stopped["transformers"] == run["transformers"]
                        and stopped["native_observation_binding"]["parent_visual_cache_binding"]
                            == binding["parent_visual_cache_binding"],
                        "stopped_scale_cache_population_or_producer_changed")
                for name in ("native.py", "data.py", "feature_cache.py", "../v3/backbone.py"):
                    require(stopped["code"][name] == run["code"][name] == sha(Path(__file__).parent / name),
                            "stopped_scale_frozen_visual_source_changed")
                previous_args = argparse.Namespace(**stopped["config"])
                previous_args.native_check = False
                previous_args.feature_cache = str(stopped_root / "train-features/scale20k-frozen-dense-v1"
                    / digest(stopped["native_observation_binding"]))
                self.stopped_scale = CappedEvaluationSamples(backbone, previous_args, [], stopped, media=None)
        self.stopped_scale_hits = 0
        self.budget = OwnedCacheBudget(self.root,
            int(config["feature_cache_max_gib"] * 2**30),
            int(config["feature_cache_reserve_gib"] * 2**30))
        self.persisted_writes = self.skipped_writes = 0
        self.legacy_hits = 0
        self.legacy_layout_rebuilds = 0

    def _read_or_decode(self, key):
        path = self._path(key)
        try:
            # Open atomically: LRU may unlink the path after this open, while
            # Unix retains the inode until this reader has finished loading it.
            with path.open("rb") as stream:
                os.utime(stream.fileno(), None)
                self.media.get(self.groups[key][0]["video"])
                entry = torch.load(stream, map_location="cpu", weights_only=True)
        except FileNotFoundError:
            entry = None
        if entry is not None:
            require(entry.get("key") == key, "scale_cache_observation_identity_differs")
            return entry, None
        rows = self.groups[key]
        first = rows[0]
        if self.stopped_scale is not None:
            previous_path = self.stopped_scale._path(key)
            try:
                with previous_path.open("rb") as stream:
                    previous = torch.load(stream, map_location="cpu", weights_only=True)
            except FileNotFoundError:
                previous = None
            if previous is not None:
                require(previous.get("key") == key, "stopped_scale_cache_observation_identity_differs")
                self.media.get(first["video"])
                if all(row["id"] in previous["layouts"] and
                       previous["layouts"][row["id"]].get("question") == question_and_answer(row)[0]
                       for row in rows):
                    self.stopped_scale_hits += 1
                    self.legacy_hits += 1
                    return previous, None
        candidates = self.old_by_observation.get(observation_descriptor(first), ())
        if not candidates:
            return None, self._decode(first)
        old_row = candidates[0]
        item = self.media.get(first["video"])
        require(item["sha256"] == self.old_videos[old_row["video"]],
                "legacy_cache_source_bytes_differ_from_qualified_new_media")
        old_key = observation_id(old_row)
        old_path = self.legacy._path(old_key)
        if not old_path.is_file():
            return None, self._decode(first)
        entry = torch.load(old_path, map_location="cpu", weights_only=True)
        require(entry.get("key") == old_key, "legacy_cache_observation_identity_differs")
        # All mutation is an ephemeral new dictionary. The legacy file and its
        # per-question layouts are never overwritten or extended.
        entry = {**entry, "key": key, "layouts": dict(entry["layouts"])}
        decoded = None
        for row in rows:
            saved = entry["layouts"].get(row["id"])
            question, _ = question_and_answer(row)
            if saved is not None and saved.get("question") == question:
                continue
            if decoded is None:
                decoded = self._decode(first)
            layout, _ = self._layout(decoded, row)
            reference = next(iter(entry["layouts"].values()))
            require(layout.frame_times == entry["frame_times"]
                    and layout.audit["frame_indices"] == reference["audit"]["frame_indices"]
                    and tuple(self.bb.merged_grid(layout.inputs["video_grid_thw"])) == tuple(entry["grid"])
                    and len(layout.frame_times) == len(entry["features"]),
                    "legacy_cache_new_question_must_use_identical_native_observation")
            entry["layouts"][row["id"]] = {
                "inputs": {name: value for name, value in layout.inputs.items()
                           if name != "pixel_values_videos"},
                "question": layout.question, "audit": layout.audit}
            self.legacy_layout_rebuilds += 1
        self.legacy_hits += 1
        return entry, decoded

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
