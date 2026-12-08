"""CPU-only official-consumer admission and registration safeguards."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "scripts" / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SCORE = load("new_history_official_score_test", "score_history_training_official.py")
REGISTER = load("new_history_official_register_test", "register_history_training_official.py")


class HistoryTrainingOfficialTests(unittest.TestCase):
    def plan(self):
        return {"schema": "trace-history-training-evaluation-plan-v1", "training_config_sha256": "cfg",
            "midpoint": {"source_commit": "older", "argv": ["--fixed128"], "source_files": {"old": "pin"}},
            "final_dev": {"source_commit": "older", "argv": ["--all512"]}, "extra_receipt": "retain"}

    def test_official_append_preserves_dev_serialization_and_original_input(self):
        previous = self.plan()
        original = copy.deepcopy(previous)
        result = REGISTER.append_official(previous, {"new_history_training_consumer": True}, "cfg")
        for phase in ("midpoint", "final_dev"):
            self.assertEqual(json.dumps(previous[phase]), json.dumps(result[phase]))
        self.assertEqual(previous, original)
        self.assertEqual(result["extra_receipt"], "retain")
        self.assertTrue(result["official"]["new_history_training_consumer"])

    def test_idempotent_registration_does_not_replace_official_pin(self):
        block = {"source_commit": "fixed", "entry_sha256": "pin"}
        value = REGISTER.append_official(self.plan(), block, "cfg")
        self.assertEqual(value, REGISTER.append_official(value, block, "cfg"))
        with self.assertRaisesRegex(ValueError, "official_source_changed"):
            REGISTER.append_official(value, {"source_commit": "different"}, "cfg")

    def test_registration_cannot_reconstruct_missing_or_other_training_dev_plan(self):
        with self.assertRaisesRegex(ValueError, "preexisting_midpoint"):
            REGISTER.append_official({"schema": "trace-history-training-evaluation-plan-v1"}, {}, "cfg")
        with self.assertRaisesRegex(ValueError, "preexisting_midpoint"):
            REGISTER.append_official(self.plan(), {}, "other-training-config")

    def test_full3035_coverage_uses_only_names_not_prediction_values(self):
        ids = ["decision-" + str(i) for i in range(3035)]
        files = [Path(hashlib.sha256(qid.encode()).hexdigest() + ".json") for qid in ids]
        with patch.object(Path, "glob", return_value=files), patch.object(Path, "read_bytes", side_effect=AssertionError("partial prediction read")):
            SCORE.complete_coverage(Path("not-read"), ids)
        with patch.object(Path, "glob", return_value=files[:-1]):
            with self.assertRaisesRegex(ValueError, "complete3035"):
                SCORE.complete_coverage(Path("not-read"), ids)
        with patch.object(Path, "glob", return_value=files + [Path("extra.json")]):
            with self.assertRaisesRegex(ValueError, "complete3035"):
                SCORE.complete_coverage(Path("not-read"), ids)

    def test_actual_new_KV_audit_keeps_unbounded_history_claims_explicit(self):
        audit = {"history_FA_policy": "drop_old_visual", "full_attention_layers": [3, 7, 11, 15, 19, 23, 27, 31],
            "pruned_before_any_question_token": True, "original_MRoPE_retained": True,
            "native_linear_and_protected_states_unchanged": True, "historical_text_KV_retained": True,
            "one_shot_prefill": True, "constant_memory_streaming_claim": False,
            "indirect_history_in_GDN_and_retained_KV_removed": False, "prefill_tokens": 100,
            "retained_KV_tokens_before_question": 25, "dropped_visual_tokens": 75,
            "KV_bytes_before_question_before_pruning": 200, "KV_bytes_before_question_after_pruning": 50,
            "absolute_token_offset": 100}
        self.assertEqual(SCORE.architecture_audit({"generation": {"history_attention": audit}}), audit)
        bad = {**audit, "constant_memory_streaming_claim": True}
        with self.assertRaisesRegex(ValueError, "actual_executed"):
            SCORE.architecture_audit({"generation": {"history_attention": bad}})
        bad = {**audit, "absolute_token_offset": 25}
        with self.assertRaisesRegex(ValueError, "absolute_offsets"):
            SCORE.architecture_audit({"generation": {"history_attention": bad}})


if __name__ == "__main__":
    unittest.main()
