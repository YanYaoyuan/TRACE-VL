"""A100 stdlib grid-interface contracts; no project/model/media execution."""
import unittest

from grid_common import expected_grid_tokens, validate_grid_tokens


def info(grids):
    counts = expected_grid_tokens(grids)
    history = len(grids) - 2
    return {"mode": "grid", "native_prefix": "all", "recent_dense_steps": 2,
            "visual_tokens_per_step": counts, "visual_tokens_total": sum(counts),
            "historical_pooled_steps": history, "historical_visual_tokens": 16 * history,
            "dense_visual_tokens": sum(counts[-2:]), "prefix_frame_count": 2 * len(grids),
            "observed_frame_count": 2 * len(grids)}


class GridRuntimeContracts(unittest.TestCase):
    def test_two_blocks_are_both_dense_with_no_historical_pooling(self):
        grids = [(3, 7), (3, 7)]
        self.assertEqual(expected_grid_tokens(grids), [21, 21])
        self.assertEqual(validate_grid_tokens(info(grids), grids), [21, 21])

    def test_three_blocks_pool_only_the_oldest_and_preserve_actual_dense_grids(self):
        grids = [(6, 11), (6, 11), (6, 11)]
        self.assertEqual(validate_grid_tokens(info(grids), grids), [16, 66, 66])

    def test_64_blocks_keep_exact62_historical16_token_blocks(self):
        grids = [(6, 11)] * 64
        counts = validate_grid_tokens(info(grids), grids)
        self.assertEqual(counts, [16] * 62 + [66, 66])
        self.assertEqual(sum(counts), 1124)

    def test_historical_grid_cannot_be_silently_clipped(self):
        with self.assertRaisesRegex(ValueError, "historical_native_grid_must_fit4"):
            expected_grid_tokens([(3, 11), (3, 11), (3, 11)])

    def test_full_or_incorrect_token_budget_is_rejected(self):
        grids = [(6, 11)] * 3
        for changed in ({**info(grids), "mode": "full"},
                        {**info(grids), "visual_tokens_per_step": [66, 66, 66]},
                        {**info(grids), "recent_dense_steps": 0}):
            with self.assertRaisesRegex(ValueError, "actual_grid4_history_and_last_two_dense"):
                validate_grid_tokens(changed, grids)


if __name__ == "__main__":
    unittest.main()
