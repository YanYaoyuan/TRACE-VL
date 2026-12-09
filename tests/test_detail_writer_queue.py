"""Scheduling decisions must use completion identity, never DEV accuracy."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('detail_writer_queue',
    Path(__file__).resolve().parents[1] / 'scripts/queue_detail_writer_pilot.py')
QUEUE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(QUEUE)


class QueueGates(unittest.TestCase):
    def test_partial_held_or_other_run_never_schedules(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertFalse(QUEUE.ready(root, 'a'))
            for phase in ('real-TRAIN-smoke', 'evaluating-complete512'):
                (root / 'status.json').write_text(json.dumps({'config_sha256': 'a', 'phase': phase}))
                self.assertFalse(QUEUE.ready(root, 'a'))
            (root / 'status.json').write_text(json.dumps({'config_sha256': 'a', 'phase': 'held'}))
            with self.assertRaises(ValueError):
                QUEUE.ready(root, 'a')
            with self.assertRaises(ValueError):
                QUEUE.ready(root, 'b')

    def test_requires_success_and_report_without_reading_quality(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'status.json').write_text(json.dumps({'config_sha256': 'a',
                'phase': 'complete', 'complete': True, 'passed': True}))
            with self.assertRaises(ValueError):
                QUEUE.ready(root, 'a')
            (root / 'report.json').write_text('contents are never read by the queue')
            self.assertTrue(QUEUE.ready(root, 'a'))


if __name__ == '__main__':
    unittest.main()
