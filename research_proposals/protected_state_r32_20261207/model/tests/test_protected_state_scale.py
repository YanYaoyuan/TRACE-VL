"""Bounded CPU contract checks for the expanded, receipt-frozen experiment."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from trace_vl.core_vlm.protected_state_cache_budget import OwnedCacheBudget

from trace_vl.core_vlm.protected_state_training import (
    FEATURE_CACHE, PARENT_CHECKPOINT, POLICY, sha, validate_curriculum,
    validate_data_receipt, validate_recipe,
)


def recipe():
    return {"updates": 1024, "qualified_TRAIN_examples": 16384,
            "general_QA": 8192, "temporal_QA": 8192,
            "global_batch": 16, "accumulation": 1, "microbatch_size": 4, "lora_rank": 32, "lora_alpha": 64,
            "seed": 17, "lr": 2e-5, "gate_lr": 2e-4, "save_every": 64,
            "memory_cap_gib": 39, "activation_cpu_offload": True,
            "feature_cache_max_gib": 64, "feature_cache_reserve_gib": 40,
            "legacy_feature_cache_reuse": False,
            "init_checkpoint": PARENT_CHECKPOINT, "legacy_feature_cache": FEATURE_CACHE,
            "feature_cache": "/separate/new-cache", "manifest": "/frozen/train.jsonl",
            "media_index": "/frozen/train-media-index.json", "dev_manifest": "/frozen/dev.jsonl",
            "dev_media_index": "/frozen/dev-media-index.json", "data_complete": "/frozen/complete.json",
            "data_complete_sha256": "0" * 64}


class ExpandedTrainingContract(unittest.TestCase):
    def test_only_declared_real_microbatches_are_accepted(self):
        for size in (2, 4):
            validate_recipe({**recipe(), "microbatch_size": size, "accumulation": 4 // size})
        for updates, count in ((256, 4096), (1280, 20480), (1024, 4096)):
            with self.assertRaises(ValueError):
                validate_recipe({**recipe(), "updates": updates, "qualified_TRAIN_examples": count})

    def test_legacy_cache_cannot_be_new_cache_writer(self):
        with self.assertRaises(ValueError):
            validate_recipe({**recipe(), "feature_cache": FEATURE_CACHE})

    def test_unique_single_epoch_admits_expansion_without_parent_population_constraint(self):
        config = recipe()
        rows = [{"id": f"new-source-{i}", "mixture_family": "general" if i < 8192 else "temporal"}
                for i in range(16384)]
        validate_curriculum(rows, 4, config)
        with self.assertRaises(ValueError):
            validate_curriculum(rows[:-1] + [rows[0]], 4, config)
        with self.assertRaises(ValueError):
            validate_curriculum(rows, 2, config)

    def test_receipt_rejects_changed_dev_asset_and_source_overlap(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = recipe()
            receipt = {"complete": True, "source_split_disjoint": True, "protocol_policy": POLICY,
                       "train_examples": 16384, "train_unique_ids": 16384, "selected_target": 16384,
                       "mixture_counts": {"general": 8192, "temporal": 8192}}
            for key, receipt_key in (("manifest", "train_manifest_sha256"),
                                     ("media_index", "train_media_index_sha256"),
                                     ("dev_manifest", "dev_manifest_sha256"),
                                     ("dev_media_index", "dev_media_index_sha256")):
                path = root / key
                path.write_text(key)
                config[key], config[key + "_sha256"] = str(path), sha(path)
                receipt[receipt_key] = sha(path)
            complete = root / "complete.json"
            complete.write_text(json.dumps(receipt))
            config.update(data_complete=str(complete), data_complete_sha256=sha(complete))
            validate_data_receipt(config)
            Path(config["dev_manifest"]).write_text("changed held-out population")
            with self.assertRaises(ValueError):
                validate_data_receipt(config)
            Path(config["dev_manifest"]).write_text("dev_manifest")
            receipt["source_split_disjoint"] = False
            complete.write_text(json.dumps(receipt))
            config["data_complete_sha256"] = sha(complete)
            with self.assertRaises(ValueError):
                validate_data_receipt(config)


    def test_bounded_new_cache_lru_keeps_parent_and_open_reader(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            namespace = root / "owned-new"
            parent = root / "parent-cache.pt"
            parent.write_bytes(b"unchanged-parent")
            budget = OwnedCacheBudget(namespace, maximum_bytes=8, reserve_bytes=40)
            paths = []
            for character in ("a", "b"):
                key = character * 64
                path = namespace / key[:2] / (key + ".pt")
                path.parent.mkdir(parents=True)
                path.write_bytes(b"1234")
                paths.append(path)
            import os
            os.utime(paths[0], ns=(1, 1))
            os.utime(paths[1], ns=(2, 2))
            with paths[0].open("rb") as reader, patch(
                    "trace_vl.core_vlm.protected_state_cache_budget.shutil.disk_usage",
                    return_value=SimpleNamespace(free=1000)):
                with budget.locked():
                    self.assertTrue(budget.reserve(4))
                self.assertFalse(paths[0].exists())
                self.assertEqual(reader.read(), b"1234")
            self.assertTrue(paths[1].is_file())
            self.assertEqual(parent.read_bytes(), b"unchanged-parent")
            self.assertEqual((budget.evicted_files, budget.evicted_bytes, budget.cached_bytes), (1, 4, 4))

    def test_cache_skips_publication_when_free_reserve_is_unavailable(self):
        with tempfile.TemporaryDirectory() as temporary:
            budget = OwnedCacheBudget(temporary, maximum_bytes=8, reserve_bytes=40)
            with patch("trace_vl.core_vlm.protected_state_cache_budget.shutil.disk_usage",
                       return_value=SimpleNamespace(free=39)):
                with budget.locked():
                    self.assertFalse(budget.reserve(4))
            with budget.locked():
                self.assertFalse(budget.reserve(9))


if __name__ == "__main__":
    unittest.main()
