"""Authored A100-only stdlib consumption contracts; no model/project imports."""
import unittest

from triad_common import consumed_indices, geometry, validate_consumed_tokens


def info(arm, blocks):
    indices = list(range(blocks)) if arm == "full" else [blocks - 2, blocks - 1]
    pairs = [[float(2 * index), float(2 * index + 1)] for index in range(blocks)]
    result = {"mode": "full", "native_prefix": "all" if arm == "full" else "recent",
        "recent_dense_steps": 0 if arm == "full" else 2,
        "visual_tokens_per_step": [66] * len(indices), "visual_tokens_total": 66 * len(indices),
        "dense_visual_tokens": 66 * len(indices), "historical_pooled_steps": 0,
        "historical_visual_tokens": 0, "observed_blocks": blocks, "observed_frame_count": 2 * blocks,
        "prefix_frame_count": 2 * len(indices), "side_readers": False, "carried_lm_state": False,
        "observed_frame_times": [time for pair in pairs for time in pair],
        "lm_prefix_frame_times": [time for index in indices for time in pairs[index]],
        "lm_prefix_step_ends": [pairs[index][-1] for index in indices]}
    if arm == "recent":
        result.update(prefix_step_indices=indices, removed_historical_wrappers=blocks - 2)
    return result, pairs


class HistoryConsumptionContracts(unittest.TestCase):
    def test_factory_routes_recent_to_frozen_native_recent_without_pooling(self):
        self.assertEqual(geometry("full"), {"native_prefix": "all", "mode": "full",
            "pool_grid": (4, 4), "recent_dense_steps": 0})
        self.assertEqual(geometry("recent"), {"native_prefix": "recent", "mode": "grid",
            "pool_grid": (4, 4), "recent_dense_steps": 2})
        with self.assertRaisesRegex(ValueError, "known_full_or_recent"):
            geometry("grid")

    def test_two_observed_blocks_are_consumed_by_both_arms(self):
        for arm in ("full", "recent"):
            actual, pairs = info(arm, 2)
            self.assertEqual(validate_consumed_tokens(actual, [(6, 11)] * 2, arm, pairs), ([0, 1], [66, 66]))

    def test_recent_uses_last_two_of_three_with_original_times(self):
        actual, pairs = info("recent", 3)
        self.assertEqual(validate_consumed_tokens(actual, [(6, 11)] * 3, "recent", pairs), ([1, 2], [66, 66]))
        wrong = {**actual, "lm_prefix_frame_times": [0., 1., 2., 3.]}
        with self.assertRaisesRegex(ValueError, "exact_original_sampled_frame_times"):
            validate_consumed_tokens(wrong, [(6, 11)] * 3, "recent", pairs)

    def test_64_block_full_is_dense_and_recent_has_only_four_consumed_frames(self):
        full, pairs = info("full", 64)
        recent, _ = info("recent", 64)
        self.assertEqual(validate_consumed_tokens(full, [(6, 11)] * 64, "full", pairs), (list(range(64)), [66] * 64))
        self.assertEqual(validate_consumed_tokens(recent, [(6, 11)] * 64, "recent", pairs), ([62, 63], [66, 66]))
        self.assertEqual(recent["observed_frame_count"], 128)
        self.assertEqual(recent["prefix_frame_count"], 4)

    def test_recent_rejects_oldest_blocks_or_pooled_visual_values(self):
        actual, pairs = info("recent", 3)
        for changed in ({**actual, "prefix_step_indices": [0, 1]},
                        {**actual, "visual_tokens_per_step": [16, 16]},
                        {**actual, "prefix_frame_count": 6},
                        {**actual, "removed_historical_wrappers": 0}):
            with self.assertRaisesRegex(ValueError, "actual_full_or_recent_dense"):
                validate_consumed_tokens(changed, [(6, 11)] * 3, "recent", pairs)

    def test_history_guard_rejects_unknown_arms_and_invalid_acquired_counts(self):
        for arm, blocks in (("grid", 3), ("recent", 1), ("full", 65), ("full", True)):
            with self.assertRaisesRegex(ValueError, "known_arm_and_two_to64"):
                consumed_indices(arm, blocks)


if __name__ == "__main__":
    unittest.main()
