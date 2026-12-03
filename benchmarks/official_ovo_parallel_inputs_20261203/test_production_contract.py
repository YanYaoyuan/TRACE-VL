"""A100-only stdlib resource/population contracts; no media or model execution."""
from pathlib import Path
from types import SimpleNamespace
import signal
import subprocess
import unittest
from unittest.mock import Mock, call, patch

from produce_official_moviepy_a100 import partition_population, terminate_owned_group, validate_resources, validate_result_population
from moviepy_clip_core import sha


def population():
    sources = {"ordinary-" + str(i): {"status": "passed"} for i in range(642)}
    sources.update({"held-0": {"status": "held", "reason": "decode_error_output"},
                    "held-1": {"status": "held", "reason": "nonincreasing_frame_pts"}})
    decisions = [SimpleNamespace(decision_id="decision-" + str(i), video="ordinary-" + str(i % 642))
                 for i in range(3033)]
    decisions += [SimpleNamespace(decision_id="held-decision-" + str(i), video="held-" + str(i)) for i in range(2)]
    return decisions, sources


class ProductionContracts(unittest.TestCase):
    def test_literal_core_and_six_case_admission_bytes_are_unchanged(self):
        root = Path(__file__).parent
        self.assertEqual(sha(root / "moviepy_clip_core.py"),
                         "d718df29864cd5f43883fde76cfcf0907213e2d9cbbfda19989074fee3fb958c")
        self.assertEqual(sha(root / "admit_moviepy_clocks_a100.py"),
                         "6e1430b97e2de1eca5e75d18ac3f02644f2dde6e6b6e3f8a0b73185c1abb0572")

    def test_worker_limits_assign_distinct_actual_available_CPUs(self):
        available = set(range(7, 71))
        for workers in (1, 16, 32):
            assigned = validate_resources(workers, 700., 200., 21600., available)
            self.assertEqual(len(assigned), workers)
            self.assertEqual(len(set(assigned)), workers)
            self.assertTrue(set(assigned) <= available)

    def test_worker_overcommit_and_wrapping_are_rejected(self):
        for workers, cpus in ((0, range(64)), (33, range(64)), (16, range(8)), (2, [3, 3])):
            with self.subTest(workers=workers, cpus=list(cpus)):
                with self.assertRaises(ValueError):
                    validate_resources(workers, 700., 200., 21600., cpus)

    def test_disk_guards_cannot_silently_shrink_or_be_nonfinite(self):
        for start, reserve in ((699., 200.), (700., 199.), (700., 701.), (float("nan"), 200.), (float("inf"), 200.)):
            with self.subTest(start=start, reserve=reserve):
                with self.assertRaisesRegex(ValueError, "invalid_parallel_resource_limits"):
                    validate_resources(16, start, reserve, 21600., range(64))
        self.assertEqual(len(validate_resources(16, 1200., 300., 21600., range(64))), 16)

    def test_timeout_is_explicit_and_bounded_at_twenty_four_hours(self):
        for timeout in (0., 86401., float("inf")):
            with self.assertRaisesRegex(ValueError, "invalid_parallel_resource_limits"):
                validate_resources(16, 700., 200., timeout, range(64))
        self.assertEqual(len(validate_resources(16, 700., 200., 86400., range(64))), 16)

    def test_full_population_keeps_two_holds_and_3033_ordinary_decisions(self):
        decisions, sources = population()
        ordinary, held = partition_population(decisions, sources)
        self.assertEqual(len(ordinary), 3033)
        self.assertEqual(len(held), 2)
        self.assertEqual(ordinary | set(held), {item.decision_id for item in decisions})
        self.assertEqual({value["status"] for value in held.values()}, {"pending_original_source_hold"})

    def test_dropped_or_duplicated_population_cannot_be_admitted(self):
        decisions, sources = population()
        for changed in (decisions[:-1], decisions[:-1] + decisions[:1]):
            with self.assertRaises(ValueError):
                partition_population(changed, sources)

    def test_smoke_limits_do_not_make_partial_denominators_or_waive_holds(self):
        decisions, sources = population()
        ordinary, held = partition_population(decisions, sources)
        results = {key: {"status": "pending_not_run"} for key in ordinary} | held
        for key in sorted(ordinary)[:8]:
            results[key] = {"status": "qualified"}
        validate_result_population(results, decisions)
        self.assertEqual(sum(value["status"] == "qualified" for value in results.values()), 8)
        with self.assertRaisesRegex(ValueError, "complete_denominator"):
            validate_result_population({key: value for key, value in results.items() if key in ordinary}, decisions)
        results["held-decision-0"] = {"status": "qualified"}
        with self.assertRaisesRegex(ValueError, "original_holds"):
            validate_result_population(results, decisions)

    def test_cleanup_kills_captured_group_even_after_leader_was_reaped(self):
        process = SimpleNamespace(pid=731, returncode=0, wait=Mock(return_value=0))
        with patch("produce_official_moviepy_a100.os.getpgid", side_effect=ProcessLookupError), \
                patch("produce_official_moviepy_a100.os.killpg") as kill:
            terminate_owned_group(process, 731, grace_seconds=.1, reap_seconds=.1)
        self.assertEqual(kill.call_args_list, [call(731, signal.SIGTERM), call(731, signal.SIGKILL)])
        self.assertEqual(process.wait.call_args_list, [call(timeout=.1), call(timeout=.1)])

    def test_cleanup_escalates_and_reaps_a_stubborn_owned_worker(self):
        process = SimpleNamespace(pid=731, returncode=None,
                                  wait=Mock(side_effect=[subprocess.TimeoutExpired("worker", .1), 0]))
        with patch("produce_official_moviepy_a100.os.getpgid", return_value=731), \
                patch("produce_official_moviepy_a100.os.killpg") as kill:
            terminate_owned_group(process, 731, grace_seconds=.1, reap_seconds=.2)
        self.assertEqual(kill.call_args_list, [call(731, signal.SIGTERM), call(731, signal.SIGKILL)])
        self.assertEqual(process.wait.call_args_list, [call(timeout=.1), call(timeout=.2)])

    def test_cleanup_never_signals_a_changed_or_unowned_group(self):
        process = SimpleNamespace(pid=731, returncode=None, wait=Mock())
        with patch("produce_official_moviepy_a100.os.getpgid", return_value=999), \
                patch("produce_official_moviepy_a100.os.killpg") as kill:
            with self.assertRaisesRegex(ValueError, "owned_worker_process_group_changed"):
                terminate_owned_group(process, 731)
            with self.assertRaisesRegex(ValueError, "owned_worker_process_group_required"):
                terminate_owned_group(process, 999)
        kill.assert_not_called()
        process.wait.assert_not_called()

    def test_cleanup_never_signals_a_reused_leader_PID(self):
        process = SimpleNamespace(pid=731, returncode=0, wait=Mock())
        with patch("produce_official_moviepy_a100.os.getpgid", return_value=731), \
                patch("produce_official_moviepy_a100.os.killpg") as kill:
            with self.assertRaisesRegex(ValueError, "owned_worker_PID_reused"):
                terminate_owned_group(process, 731)
        kill.assert_not_called()
        process.wait.assert_not_called()


if __name__ == "__main__":
    unittest.main()
