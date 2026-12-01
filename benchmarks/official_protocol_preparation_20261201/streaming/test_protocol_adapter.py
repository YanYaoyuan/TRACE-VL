"""Standalone CPU contract source; no model, media, network or project import."""
import copy
import shutil
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from protocol_adapter import (
    Locator,
    UpstreamContract,
    completion_gate,
    mc_request,
    mc_scoring_gate,
    observation_window,
    proactive_poll_times,
    proactive_should_emit,
    proactive_window,
    score_mc_raw,
    score_proactive_raw,
    sqa_request,
)


def question(index, **changes):
    row = {"time_stamp": f"00:00:{10 + index:02}", "question": f"Synthetic question {index}?",
           "options": ["one", "two", "three", "four"], "task_type": "SQA", "answer": "A"}
    row.update(changes)
    return row


class ProtocolContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = UpstreamContract()

    def test_main60_and_full_are_explicit_distinct_reset_windows(self):
        main, full = observation_window("00:01:20", "main60"), observation_window("00:01:20", "full")
        self.assertEqual((main.start, main.end), (20, 80))
        self.assertEqual((full.start, full.end), (0, 80))
        self.assertTrue(main.reset_model_state and full.reset_model_state and main.end_exclusive)
        self.assertEqual(observation_window("00:00:10", "main60").start, 0)
        with self.assertRaises(ValueError):
            observation_window("00:00:10", "unspecified")

    def test_mc_request_uses_official_literal_and_excludes_gold_metadata(self):
        data = [{"video_path": "synthetic.mp4", "questions": [question(0, task_type="OP")]}]
        first = mc_request(self.contract, data, Locator(0, 0, 0), "real", "main60")
        changed = copy.deepcopy(data)
        changed[0]["questions"][0].update(answer="D", ground_truth_output="PRIVATE-GOLD",
                                            ground_truth_time_stamp="09:59:59")
        second = mc_request(self.contract, changed, Locator(0, 0, 0), "real", "main60")
        self.assertEqual(first, second)
        self.assertNotIn("answer", asdict(first.question))
        self.assertNotIn("PRIVATE-GOLD", first.prompt)
        template = self.contract.constant("src/benchmark/StreamingBench.py", "PROMPT_TEMPLATE")
        expected = template.format("Synthetic question 0?", "A. one", "B. two", "C. three", "D. four")
        self.assertEqual(first.prompt, expected + "\n\nThe best option is:")

    def test_sqa_current_future_gold_cannot_change_prompt_but_previous_gold_can(self):
        data = [[{"video_path": "synthetic.mp4", "questions": [question(i) for i in range(3)]}]]
        request = sqa_request(self.contract, data, Locator(0, 0, 1), "main60")
        changed = copy.deepcopy(data)
        changed[0][0]["questions"][1]["answer"] = "C"
        changed[0][0]["questions"][2]["answer"] = "D"
        self.assertEqual(request, sqa_request(self.contract, changed, Locator(0, 0, 1), "main60"))
        changed[0][0]["questions"][0]["answer"] = "B"
        alternative = sqa_request(self.contract, changed, Locator(0, 0, 1), "main60")
        self.assertNotEqual(request.prompt, alternative.prompt)
        self.assertIn("Answer: A;", request.prompt)
        self.assertIn("Answer: B;", alternative.prompt)

    def test_sqa_resume_reconstructs_history_across_subsets_and_ignores_predictions(self):
        data = [[{"video_path": "synthetic.mp4", "questions": [question(0)]},
                 {"video_path": "synthetic.mp4", "questions": [question(1), question(2)]}]]
        expected = sqa_request(self.contract, data, Locator(0, 1, 1), "full")
        resumed = copy.deepcopy(data)
        resumed[0][0]["questions"][0]["FakeModel"] = "D"
        resumed[0][1]["questions"][0]["FakeModel"] = "C"
        self.assertEqual(expected, sqa_request(self.contract, resumed, Locator(0, 1, 1), "full"))
        self.assertEqual(expected.previous_gold_entries, 2)
        self.assertEqual(expected.prompt.count("Answer: A;"), 2)

    def test_sqa_refuses_a_future_gold_time_or_cross_source_context(self):
        data = [[{"video_path": "synthetic.mp4", "questions": [question(0), question(1)]}]]
        data[0][0]["questions"][0]["time_stamp"] = "00:00:30"
        with self.assertRaises(ValueError):
            sqa_request(self.contract, data, Locator(0, 0, 1), "main60")
        cross = [[{"video_path": "other.mp4", "questions": [question(0)]},
                  {"video_path": "synthetic.mp4", "questions": [question(1)]}]]
        with self.assertRaises(ValueError):
            sqa_request(self.contract, cross, Locator(0, 1, 0), "main60")

    def test_po_target_output_is_condition_input_but_target_time_is_not_prompt_input(self):
        prompt = self.contract.proactive_prompt("Emit the event", target_output="TARGET-TEXT")
        self.assertIn("TARGET-TEXT", prompt)
        self.assertEqual(proactive_poll_times("00:00:10", "00:00:13"), tuple(range(11, 18)))
        window = proactive_window("00:00:10", 17)
        self.assertEqual((window.start, window.end), (10, 17))
        self.assertEqual(window.setting, "pinned-po-start-to-poll")
        self.assertTrue(proactive_should_emit("Yesterday"))  # Faithful upstream substring behavior.
        self.assertFalse(proactive_should_emit("no"))

    def test_po_joint_score_uses_last_assistant_and_inclusive_two_second_gate(self):
        result = {"answered": 15, "dialog_history": [
            {"role": "assistant", "content": "yes", "time": 15},
            {"role": "assistant", "content": "TARGET-TEXT", "time": 15}]}
        kwargs = {"private_ground_truth_time_stamp": "00:00:13", "private_ground_truth_output": "TARGET-TEXT"}
        self.assertTrue(score_proactive_raw(result, **kwargs)["answer_correct"])
        result["dialog_history"][-1]["time"] = 16
        self.assertFalse(score_proactive_raw(result, **kwargs)["time_correct"])
        self.assertFalse(score_proactive_raw(result, **kwargs)["answer_correct"])
        result["dialog_history"][-1].update(time=15, content="target-text")
        self.assertTrue(score_proactive_raw(result, **kwargs)["time_correct"])
        self.assertFalse(score_proactive_raw(result, **kwargs)["answer_correct"])

    def test_mc_primary_is_first_raw_character_without_cleanup_or_logit_substitution(self):
        self.assertTrue(score_mc_raw("A with explanation", "A")["upstream_first_character_correct"])
        self.assertFalse(score_mc_raw("A with explanation", "A")["exact_single_letter_format"])
        self.assertFalse(score_mc_raw("\nA", "A")["upstream_first_character_correct"])
        self.assertFalse(score_mc_raw("", "A")["raw_nonempty"])
        self.assertIsNone(score_mc_raw("", "A")["upstream_first_character_correct"])
        self.assertFalse(score_mc_raw("The answer is A", "A")["upstream_first_character_correct"])

    def test_coverage_refuses_missing_duplicate_or_extra_before_reading_outcomes(self):
        expected = [Locator(0, 0, 0), Locator(0, 0, 1)]
        class UnreadableOutcome:
            def __float__(self):
                raise AssertionError("outcome was inspected before coverage")
        predictions = [{"locator": expected[0], "correct": UnreadableOutcome()}]
        with self.assertRaises(ValueError):
            completion_gate(expected, predictions)
        with self.assertRaises(ValueError):
            completion_gate(expected, predictions * 2)
        complete = predictions + [{"locator": expected[1], "correct": UnreadableOutcome()}]
        self.assertEqual(completion_gate(expected, complete)["questions"], 2)
        with self.assertRaises(ValueError):
            completion_gate(expected, complete + [{"locator": Locator(1, 0, 0)}])
        with self.assertRaises(ValueError):
            mc_scoring_gate(expected, [{"locator": key, "response": ""} for key in expected])
        proof = mc_scoring_gate(expected, [{"locator": key, "response": "A"} for key in expected])
        self.assertTrue(proof["all_raw_responses_nonempty"])

    def test_source_authentication_rejects_prompt_tampering(self):
        original = Path(__file__).parent
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary)
            shutil.copyfile(original / "source-pins.json", target / "source-pins.json")
            shutil.copytree(original / "upstream", target / "upstream")
            prompt = target / "upstream/src/benchmark/StreamingBench.py"
            prompt.write_bytes(prompt.read_bytes() + b"\n# modified\n")
            with self.assertRaises(ValueError):
                UpstreamContract(target)


if __name__ == "__main__":
    unittest.main()
