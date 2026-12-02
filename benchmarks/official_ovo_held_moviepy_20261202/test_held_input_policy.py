"""A100-only stdlib contracts; no media, project imports, models or GPU."""
import copy
import unittest

from held_input_policy import DIAGNOSTIC_CODE_SHA, EXPECTED_COUNTS, EXPECTED_REASONS, validate_diagnostic_receipt


class DiagnosticContracts(unittest.TestCase):
    def fixture(self):
        return {"complete": True, "anonymous": True, "diagnostic_only": True,
                "census_receipt_sha256": "census-bytes", "script_sha256": DIAGNOSTIC_CODE_SHA,
                "sources_examined": 2, "all_census_sources_retained": 644,
                "all_census_decisions_retained": 3035, "original_hold_reason_counts": dict(EXPECTED_REASONS),
                "source_mutation": False, "timestamps_rewritten": False, "clips_created": 0,
                "official_sources_newly_qualified": 0, "official_runner_admitted": False,
                "official_quality_result": False, "counts": dict(EXPECTED_COUNTS)}

    def test_supported_summary_is_only_an_attempt_precondition(self):
        validate_diagnostic_receipt(self.fixture(), census_sha="census-bytes")

    def test_false_or_mutating_diagnostic_rejected(self):
        for key, value in (("complete", False), ("diagnostic_only", False),
                           ("source_mutation", True), ("timestamps_rewritten", True),
                           ("official_sources_newly_qualified", 2), ("official_runner_admitted", True)):
            with self.subTest(key=key):
                receipt = {**self.fixture(), key: value}
                with self.assertRaisesRegex(ValueError, "complete_bound_two_held_diagnostic_required"):
                    validate_diagnostic_receipt(receipt, census_sha="census-bytes")

    def test_unbound_census_or_diagnostic_code_rejected(self):
        for key in ("census_receipt_sha256", "script_sha256"):
            with self.subTest(key=key):
                receipt = {**self.fixture(), key: "unbound"}
                with self.assertRaisesRegex(ValueError, "complete_bound_two_held_diagnostic_required"):
                    validate_diagnostic_receipt(receipt, census_sha="census-bytes")

    def test_missing_dirty_or_decreasing_decode_evidence_rejected(self):
        for key, value in (("framemd5_exit_zero", 1), ("framemd5_zero_stderr", 1),
                           ("framemd5_count_matches_probe", 1), ("original_decreasing_PTS_pairs", 1),
                           ("previous_decoder_reported_error", 1)):
            with self.subTest(key=key):
                receipt = copy.deepcopy(self.fixture())
                receipt["counts"][key] = value
                with self.assertRaisesRegex(ValueError, "exact_supported_diagnostic_results_required"):
                    validate_diagnostic_receipt(receipt, census_sha="census-bytes")


if __name__ == "__main__":
    unittest.main()
