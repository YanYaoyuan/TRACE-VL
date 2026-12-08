"""CPU-only deterministic tests; no VLM construction or model imports."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location("history_channel_scoring", Path(__file__).resolve().parents[1] / "scripts/score_history_channel.py")
SCORER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCORER)
TRAINING_SPEC = importlib.util.spec_from_file_location("history_training_scoring", Path(__file__).resolve().parents[1] / "scripts/score_history_training.py")
TRAINING = importlib.util.module_from_spec(TRAINING_SPEC)
TRAINING_SPEC.loader.exec_module(TRAINING)
LAUNCH_SPEC = importlib.util.spec_from_file_location("history_training_launcher", Path(__file__).resolve().parents[1] / "scripts/launch_history_channel_training.py")
LAUNCHER = importlib.util.module_from_spec(LAUNCH_SPEC)
LAUNCH_SPEC.loader.exec_module(LAUNCHER)


def row(qid, source, losses, correct=(False, False, False, False)):
    return {"id": qid, "source_group": source, "mixture_family": "general", "cells": {
        cell: {"option_normalized_gold_nll": loss, "teacher_answer_eos_nll": loss + .5,
               "raw_accuracy": bool(accuracy), "parser_valid": True}
        for cell, loss, accuracy in zip(SCORER.CELLS, losses, correct)}}


class HistoryChannelScoringTests(unittest.TestCase):
    def test_hand_computed_source_equal_cells_and_interaction(self):
        rows = [row("a1", "A", [2, 1, 4, 2], [1, 1, 0, 1]),
                row("a2", "A", [4, 3, 6, 4], [1, 0, 0, 1]),
                row("b", "B", [1, 2, 3, 1], [0, 0, 0, 1])]
        result = SCORER.paired_statistics(rows, replicates=40)
        self.assertEqual(result["source_groups"], 2)
        self.assertEqual([result["cell_source_means"][c]["option_normalized_gold_nll"] for c in SCORER.CELLS], [2, 2, 4, 2])
        effects = result["higher_is_better_contrasts"]
        self.assertEqual(effects["full_protected_minus_capacity"]["option_normalized_gold_nll"]["estimate"], 0)
        self.assertEqual(effects["restricted_protected_minus_capacity"]["option_normalized_gold_nll"]["estimate"], 2)
        self.assertEqual(effects["interaction_restricted_minus_full"]["option_normalized_gold_nll"]["estimate"], 2)
        self.assertEqual(effects["interaction_restricted_minus_full"]["raw_accuracy"]["estimate"], 125)

    def test_repeating_identical_question_within_source_does_not_reweight_source(self):
        rows = [row("a", "A", [1, 2, 3, 4]), row("b", "B", [5, 4, 3, 2])]
        repeated = copy.deepcopy(rows)
        repeated.extend({**copy.deepcopy(rows[0]), "id": "a-repeat-" + str(i)} for i in range(8))
        a = SCORER.paired_statistics(rows, replicates=30)
        b = SCORER.paired_statistics(repeated, replicates=30)
        self.assertEqual(a["cell_source_means"], b["cell_source_means"])
        self.assertEqual(a["higher_is_better_contrasts"], b["higher_is_better_contrasts"])

    def test_no_effect_negative_control_has_exact_zero_paired_intervals(self):
        rows = [row("a", "A", [1, 1, 1, 1]), row("b", "B", [3, 3, 3, 3])]
        result = SCORER.paired_statistics(rows, replicates=100)
        for effect in result["higher_is_better_contrasts"].values():
            self.assertEqual(effect["option_normalized_gold_nll"]["source_paired95_interval"], [0., 0.])
            self.assertEqual(effect["raw_accuracy"]["source_paired95_interval"], [0., 0.])

    def test_capacity_collapse_is_not_absolute_protected_success(self):
        result = SCORER.paired_statistics([row("a", "A", [1., 1., 3., 1.2])], replicates=20)
        self.assertGreater(result["higher_is_better_contrasts"]["interaction_restricted_minus_full"]["option_normalized_gold_nll"]["estimate"], 0)
        self.assertLess(result["protected_restricted_vs_capacity_full_NLL_benefit"]["estimate"], 0)
        self.assertGreater(result["absolute_restriction_cost_positive_is_worse"]["protected"]["NLL_increase_full_to_restricted"]["estimate"], 0)
        self.assertIs(result["relative_gap_alone_is_method_success"], False)

    def test_fixed_seed_reproduces_shared_paired_draws(self):
        rows = [row(str(i), str(i), [i + 1., i * .7 + 1., i * .3 + 1., i * .2 + 1.]) for i in range(7)]
        self.assertEqual(SCORER.paired_statistics(rows, replicates=60, seed=23), SCORER.paired_statistics(rows, replicates=60, seed=23))

    def test_strict_raw_parser_does_not_force_or_cleanup_answers(self):
        self.assertEqual(SCORER.raw_letter(" A\n", 4), 0)
        self.assertEqual(SCORER.raw_letter("E", 5), 4)
        for answer in ("a", "A.", "Answer: A", "A because", "", "E"):
            self.assertIsNone(SCORER.raw_letter(answer, 4))

    def test_missing_cell_fails_before_reading_prediction_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for cell in SCORER.CELLS[:-1]:
                folder = root / "private/questions" / cell
                folder.mkdir(parents=True)
                (folder / (hashlib.sha256(b"q").hexdigest() + ".json")).write_text("invalid JSON must not be read")
            with self.assertRaisesRegex(ValueError, "complete_frozen_ID_populations"):
                SCORER.require_coverage(root, ["q"])

    def test_extra_prediction_cannot_change_population(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for cell in SCORER.CELLS:
                folder = root / "private/questions" / cell
                folder.mkdir(parents=True)
                (folder / (hashlib.sha256(b"q").hexdigest() + ".json")).write_text("{}")
            paths = SCORER.require_coverage(root, ["q"])
            self.assertEqual(set(paths), set(SCORER.CELLS))
            (root / "private/questions" / SCORER.CELLS[0] / "extra.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "complete_frozen_ID_populations"):
                SCORER.require_coverage(root, ["q"])

    def test_midpoint_scorer_independently_matches_label_blind_launcher_registration(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "dev.jsonl"
            rows = [{"id": "q" + str(i), "source_group": "source" + str(i // 2),
                "mixture_family": "general" if i < 256 else "temporal", "answer": i % 2}
                for i in range(512)]
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
            config = {"training": {"dev_manifest": str(manifest), "dev_manifest_sha256": SCORER.sha(manifest)}}
            selection = LAUNCHER.midpoint_ids(config, root)
            selected, receipt_sha = TRAINING.selected_manifest(config, root, 256)
            self.assertEqual([row["id"] for row in selected], SCORER.read(selection)["ids"])
            self.assertEqual(len(selected), 128)
            self.assertEqual(sum(row["mixture_family"] == "general" for row in selected), 64)
            self.assertEqual(len({row["source_group"] for row in selected}), 128)
            self.assertEqual(receipt_sha, SCORER.sha(selection))
            final, receipt_sha = TRAINING.selected_manifest(config, root, 1024)
            self.assertEqual(len(final), 512)
            self.assertIsNone(receipt_sha)

    def test_changed_midpoint_subset_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "dev.jsonl"
            rows = [{"id": "q" + str(i), "source_group": "source" + str(i // 2),
                "mixture_family": "general" if i < 256 else "temporal", "answer": i % 2}
                for i in range(512)]
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
            config = {"training": {"dev_manifest": str(manifest), "dev_manifest_sha256": SCORER.sha(manifest)}}
            path = LAUNCHER.midpoint_ids(config, root)
            receipt = SCORER.read(path)
            receipt["ids"][0] = "an_outcome_selected_question"
            path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "prospective_source_roundrobin"):
                TRAINING.selected_manifest(config, root, 256)


if __name__ == "__main__":
    unittest.main()
