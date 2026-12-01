"""A100 CPU source contracts; no local test execution."""
import copy
import importlib.util
from pathlib import Path
import unittest

_SPEC = importlib.util.spec_from_file_location('ordered_final_analysis', Path(__file__).resolve().parents[1] / 'final_analysis.py')
fa = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fa)


class FinalAnalysisContracts(unittest.TestCase):
    def test_raw_prediction_correct_field_is_recomputed(self):
        row = {"id": "private", "video": "/private", "options": ["a", "b"], "answer": 0, "task": "OCR"}
        prediction = {"run": "run", "id": "private", "video": "/private", "task": "OCR",
                      "option_logits": [0., 0.], "gold_option_nll": .6931471805599453,
                      "answer": "A.", "metric": "strict_mc_accuracy", "correct": True, "choice": 0}
        self.assertEqual(fa.metrics(row, prediction, "run")["accuracy"], 1)
        prediction["correct"] = False
        with self.assertRaises(ValueError):
            fa.metrics(row, prediction, "run")

    def test_no_RT_is_unestablished_not_BT_substitution(self):
        rows = [{"cluster": "x", "task": "EPM", "nll": .5, "accuracy": 1}]
        self.assertFalse(fa.paired(rows, rows, macro_tasks=[], draws=20)["established"])

    def test_cluster_bootstrap_deterministic_and_question_weighted(self):
        left = [{"cluster": "a", "task": "x", "nll": 0., "accuracy": 1}] * 3 + [
            {"cluster": "b", "task": "x", "nll": 2., "accuracy": 0}]
        right = [{**item, "nll": 1., "accuracy": 0} for item in left]
        result = fa.paired(left, right, draws=100)
        self.assertEqual(result, fa.paired(left, right, draws=100))
        self.assertEqual(result["nll"]["delta_T_minus_control"], -.5)
        self.assertEqual(result["accuracy"]["delta_T_minus_control"], 75.)

    def test_available_RT_macro_equal_task_weight_not_question_weight(self):
        left = [{"cluster": "a", "task": "OCR", "nll": 0., "accuracy": 1}] * 3 + [
            {"cluster": "a", "task": "ACR", "nll": 0., "accuracy": 0}]
        right = [{**item, "accuracy": 0} for item in left]
        result = fa.paired(left, right, macro_tasks=["OCR", "ACR"], draws=20)
        self.assertEqual(result["accuracy"]["delta_T_minus_control"], 50.)

    def test_missing_task_in_resample_holds_instead_of_renormalizing(self):
        rows = [{"cluster": "a", "task": "OCR", "nll": 0., "accuracy": 1},
                {"cluster": "b", "task": "ACR", "nll": 0., "accuracy": 1}]
        result = fa.paired(rows, rows, macro_tasks=["OCR", "ACR"], draws=100)
        self.assertFalse(result["established"])

    def test_both_primary_comparisons_practical_and_retention_required(self):
        good = {"established": True, "nll": {"ci95": [-.02, -.01]},
                "accuracy": {"delta_T_minus_control": 1.1, "ci95": [-.5, 2.]}}
        comparisons = {"T_minus_F": copy.deepcopy(good), "T_minus_S": copy.deepcopy(good)}
        self.assertEqual(fa.decide(comparisons, comparisons)["development_progression"], "continue_to_review")
        for failure in ("primary", "effect", "retention"):
            primary, retention = copy.deepcopy(comparisons), copy.deepcopy(comparisons)
            if failure == "primary":
                primary["T_minus_S"]["nll"]["ci95"][1] = 0.
            elif failure == "effect":
                primary["T_minus_F"]["accuracy"]["delta_T_minus_control"] = .9
            else:
                retention["T_minus_F"]["established"] = False
            self.assertEqual(fa.decide(primary, retention)["development_progression"], "hold_no_scale_up")


if __name__ == "__main__":
    unittest.main()
