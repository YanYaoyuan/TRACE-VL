"""Exercise real process cleanup without model, media or GPU work."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('learned_supervisor_test',
    Path(__file__).resolve().parents[1] / 'scripts/supervise_learned_detail.py')
SUPERVISOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUPERVISOR)


class OwnedProcesses(unittest.TestCase):
    def test_busy_cards_are_skipped_and_free_cards_are_sorted_by_headroom(self):
        with patch.object(SUPERVISOR.subprocess, 'check_output', return_value='0, 5000\n1, 40000\n2, 20000\n3, 35000\n'):
            self.assertEqual(SUPERVISOR.available_gpus([0, 1, 2, 3]), [1, 3, 2])
            self.assertEqual(SUPERVISOR.available_gpus([0, 2, 3], busy=[3]), [2])

    def test_one_free_card_is_enough_and_no_free_card_does_not_grant_a_slot(self):
        with patch.object(SUPERVISOR.subprocess, 'check_output', return_value='0, 4000\n1, 5000\n2, 20000\n3, 6000\n'):
            self.assertEqual(SUPERVISOR.available_gpus([0, 1, 2, 3]), [2])
            self.assertEqual(SUPERVISOR.available_gpus([0, 1, 3]), [])

    def test_cleanup_reaps_own_children_and_leaves_another_job_running(self):
        unrelated = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(60)'], start_new_session=True)
        own = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(60)'], start_new_session=True)
        try:
            SUPERVISOR.stop_owned_children([(own, None)], grace_seconds=.2)
            self.assertIsNotNone(own.poll())
            self.assertIsNone(unrelated.poll())
            # Already-reaped children are harmless on a repeated cleanup.
            SUPERVISOR.stop_owned_children([(own, None)], grace_seconds=.2)
        finally:
            for child in (own, unrelated):
                if child.poll() is None:
                    child.kill()
                child.wait(timeout=5)

    def test_normal_completed_child_requires_no_termination(self):
        child = subprocess.Popen([sys.executable, '-c', 'pass'], start_new_session=True)
        self.assertEqual(child.wait(timeout=5), 0)
        SUPERVISOR.stop_owned_children([(child, None)], grace_seconds=.2)
        self.assertEqual(child.returncode, 0)


if __name__ == '__main__':
    unittest.main()
