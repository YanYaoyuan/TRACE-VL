"""A100 CPU-only contracts; no project, Torch or model imports."""
import tempfile
import unittest
from pathlib import Path

from contract import (PARENT, TRAIN_PROTOCOL, configuration, digest, geometry, validate_checkpoint_metadata,
                      validate_data, validate_geometry)
from finalize import paired, paired_task_macro


class Contracts(unittest.TestCase):
    def proof(self, arm, blocks=4):
        dense = [64] * blocks
        counts = dense if arm == "full" else [16] * (blocks - 2) + dense[-2:]
        return {**geometry(arm), "observed_blocks": blocks, "actual_grid_per_block": [[8, 8]] * blocks,
                "visual_tokens_per_step": counts, "visual_tokens_total": sum(counts),
                "actual_frame_count": 2 * blocks, "observed_dense_visual_tokens": sum(dense),
                "side_readers": False, "carried_lm_state": False}

    def checkpoint(self, arm, update):
        training = {"protocol": TRAIN_PROTOCOL, "full_history_release": {"release": "new"},
            "full_history_arm": arm, "full_history_schedule_sha256": "a" * 64,
            "config": {**geometry(arm), "full_history_arm": arm, "updates": 256, "steps": 64,
                       "pixels": 65536, "timestamp_policy": "native-index-fps"},
            "initial_checkpoint": {**PARENT, "full_history_continuation": {
                "authorized": True, "optimizer_reused": False, "arm": arm, "parent": PARENT}}}
        training["id"] = digest(training)
        return training, {"run": training["id"], "update": update}

    def test_true_full_native_and_grid_are_distinct(self):
        validate_geometry(self.proof("full"), "full")
        validate_geometry(self.proof("grid"), "grid")
        bad = self.proof("full")
        bad["visual_tokens_per_step"] = [16, 16, 64, 64]
        bad["visual_tokens_total"] = sum(bad["visual_tokens_per_step"])
        with self.assertRaisesRegex(ValueError, "native_tokens_dropped"):
            validate_geometry(bad, "full")

    def test_OVO_warmups_retained_but_nextqa_exact_cap_required(self):
        validate_geometry(self.proof("full", 2), "full")
        with self.assertRaisesRegex(ValueError, "actual_native_geometry_differs"):
            validate_geometry(self.proof("full", 2), "full", exact_cap=True)

    def test_only_three_prospective_checkpoint_read_pairs(self):
        for arm, mode in (("grid", "grid"), ("grid", "full"), ("full", "full")):
            self.assertEqual(configuration(arm, mode), arm + "_" + mode)
        with self.assertRaisesRegex(ValueError, "unplanned_checkpoint_read"):
            configuration("full", "grid")

    def test_CP2_allowed_only_for_explicit_TRAIN_smoke(self):
        training, receipt = self.checkpoint("full", 2)
        validate_checkpoint_metadata(training, receipt, "full", {"release": "new"}, smoke=True)
        with self.assertRaisesRegex(ValueError, "trained_checkpoint_arm_geometry_or_parent_differs"):
            validate_checkpoint_metadata(training, receipt, "full", {"release": "new"})

    def test_checkpoint_arm_or_parent_misbinding_rejected(self):
        training, receipt = self.checkpoint("grid", 256)
        with self.assertRaisesRegex(ValueError, "trained_checkpoint_arm_geometry_or_parent_differs"):
            validate_checkpoint_metadata(training, receipt, "full", {"release": "new"})
        training["initial_checkpoint"]["run"] = "wrong-parent"
        training["id"] = digest({key: value for key, value in training.items() if key != "id"})
        receipt["run"] = training["id"]
        with self.assertRaisesRegex(ValueError, "trained_checkpoint_arm_geometry_or_parent_differs"):
            validate_checkpoint_metadata(training, receipt, "grid", {"release": "new"})

    def test_changed_development_input_bytes_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest, media = Path(folder) / "manifest.jsonl", Path(folder) / "media.json"
            manifest.write_text("changed")
            media.write_text("{}")
            protocol = {"evaluation": {"datasets": {"ovo": {"manifest": str(manifest),
                "media_index": str(media), "manifest_sha256": "wrong", "media_index_sha256": "wrong", "questions": 674}}}}
            with self.assertRaisesRegex(ValueError, "fixed_development_input_bytes_changed"):
                validate_data(protocol, "ovo")

    def test_paired_constant_effect_keeps_direction_and_source_weighting(self):
        left = [{"id": str(i), "source": str(i // 2), "nll": 1., "correct": 1} for i in range(6)]
        right = [{**row, "nll": 2., "correct": 0} for row in left]
        result = paired(left, right)
        self.assertEqual(result["NLL_full_configuration_minus_control"]["ci95"], [-1., -1.])
        self.assertEqual(result["accuracy_pp_full_configuration_minus_control"]["ci95"], [100., 100.])

    def test_equal_task_macro_differs_from_question_weighting(self):
        left = [{"id": str(i), "source": "same-source", "task": "A" if i == 0 else "B",
                 "nll": 1. if i == 0 else 2., "correct": int(i == 0)} for i in range(10)]
        right = [{**row, "nll": 2., "correct": 0} for row in left]
        result = paired_task_macro(left, right)
        self.assertEqual(result["NLL_left_minus_right"]["ci95"], [-.5, -.5])
        self.assertEqual(result["accuracy_pp_left_minus_right"]["ci95"], [50., 50.])


if __name__ == "__main__":
    unittest.main()
