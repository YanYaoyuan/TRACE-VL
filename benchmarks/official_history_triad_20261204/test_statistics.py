"""A100 stdlib statistic/evidence contracts; no model, media or project imports."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from score_complete import (TASKS, coverage, interval_reading, official_metrics, paired_triad,
                            require_full_replay, temporal_annotations)


def row(cluster, task, full=1, compressed=0, recent=0):
    return {"cluster": cluster, "task": task,
            "correct": {"full": full, "compressed": compressed, "recent": recent},
            "seconds": {"full": 3., "compressed": 2., "recent": 1.}}


class StatisticsContracts(unittest.TestCase):
    def test_official_category_macro_is_not_question_weighted(self):
        totals = {task: (0, 1) for task in TASKS}
        totals["REC"] = (100, 100)
        value = official_metrics(totals)
        self.assertAlmostEqual(value["category:forward"], 100 / 3)
        self.assertAlmostEqual(value["overall"], 100 / 9)
        self.assertNotAlmostEqual(value["overall"], 100 * 100 / 111)

    def test_three_paired_contrasts_reuse_source_draws_and_fixed_tasks(self):
        rows = [row(cluster, task) for cluster in ("source-a", "source-b") for task in TASKS]
        value = paired_triad(rows, replicates=32, seed=23)
        self.assertEqual(value["exact_source_byte_clusters"], 2)
        self.assertEqual(value["rejected_empty_task_resamples"], 0)
        effects = value["paired_comparisons"]
        self.assertEqual(effects["full_minus_compressed"]["effects"]["overall"]["source_cluster95_interval_pp"], [100., 100.])
        self.assertEqual(effects["full_minus_recent"]["effects"]["overall"]["delta_pp"], 100.)
        self.assertEqual(effects["compressed_minus_recent"]["effects"]["overall"]["source_cluster95_interval_pp"], [0., 0.])

    def test_many_polls_from_one_video_are_not_independent_samples(self):
        rows = [row(source, task, 0, 0, 0) for source in ("a", "b") for task in TASKS if task != "REC"]
        rows += [row("a", "REC", 1, 0, 0) for _ in range(100)]
        rows += [row("b", "REC", 0, 1, 0)]
        value = paired_triad(rows, replicates=128, seed=23)
        interval = value["paired_comparisons"]["full_minus_compressed"]["effects"]["overall"]["source_cluster95_interval_pp"]
        self.assertLess(interval[0], 0)
        self.assertGreater(interval[1], 0)
        self.assertEqual(value["exact_source_byte_clusters"], 2)

    def test_zero_crossing_alone_does_not_establish_equivalence(self):
        wide = interval_reading([-3., 3.], margin=2.)
        self.assertEqual(wide["direction"], "unresolved")
        self.assertFalse(wide["within_predeclared_practical_margin"])
        narrow = interval_reading([-1., 1.], margin=2.)
        self.assertTrue(narrow["within_predeclared_practical_margin"])
        self.assertEqual(narrow["direction"], "unresolved")

    def test_clue_timing_is_preserved_without_inventing_a_past_evidence_interval(self):
        decision = SimpleNamespace(task="CRR", parent_index=0, poll_index=0)
        value = temporal_annotations({"ask_time": 50., "clue_time": 40., "test_info": [{"realtime": 45., "type": 0}]}, decision)
        self.assertEqual(value["native_parent_temporal_fields"]["clue_time"], 40.)
        self.assertIsNone(value["supporting_evidence_intervals"])
        self.assertIn("not a past-memory", value["task_interpretation"])
        self.assertFalse(value["original_source_to_encoded_affine_mapping_assumed"])

    def test_complete_coverage_and_exact_full_replay_cannot_be_relaxed(self):
        ids = [str(index) for index in range(3035)]
        names = [SimpleNamespace(name=hashlib.sha256(key.encode()).hexdigest() + ".json") for key in ids[:-1]]
        with patch.object(Path, "glob", return_value=names):
            with self.assertRaisesRegex(ValueError, "all_three_complete3035"):
                coverage(Path("unopened"), ids)
        prior = {"raw_response": "A", "generation": {"token_ids": [12], "response": "A", "eos": True}}
        require_full_replay(prior, prior)
        with self.assertRaisesRegex(ValueError, "exactly_match_saved_GF"):
            require_full_replay({"raw_response": "A", "generation": {"token_ids": [13], "response": "A", "eos": True}}, prior)


if __name__ == "__main__":
    unittest.main()
