"""CPU-only source contracts; no Torch imports, media operations or GPU calls."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import contextlib
import io
import json

_SPEC = importlib.util.spec_from_file_location('engineering_admit', Path(__file__).with_name('admit.py'))
admit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(admit)


class AdmissionContracts(unittest.TestCase):
    def test_v3_refuses_calibrated_subject_before_runtime_import(self):
        with self.assertRaisesRegex(ValueError, 'baseline_none_only'):
            admit.run_subject('conserved', None, None, None, None, None)

    def _read(self, path):
        if path.name == 'status.json':
            return {'stage': 'completed', 'final_report_sha256': 'a' * 64}
        if path.name == 'independent-audit.json':
            return {'complete': True, 'passed': True, 'controller_report_sha256': 'a' * 64}
        if path.name == 'release.json':
            return {'id': admit.RELEASE}
        raise AssertionError('unexpected_read')

    def test_all_four_free_A100s_required(self):
        free = '\n'.join(f'{i}, 80000, NVIDIA A100-SXM4-80GB' for i in range(4))
        with patch.object(admit, 'read', side_effect=self._read), \
             patch.object(admit, 'sha', return_value='a' * 64), \
             patch.object(admit.subprocess, 'check_output', side_effect=[free, '']):
            self.assertEqual(admit.exact_complete_and_free_gpus()['owned_visible_GPU'], 0)

    def test_unrelated_compute_or_occupied_memory_holds(self):
        free = '\n'.join(f'{i}, 80000, NVIDIA A100-SXM4-80GB' for i in range(4))
        occupied = free.replace('1, 80000', '1, 12000')
        for outputs, code in (([free, '2345, unrelated.py'], 'compute_active'),
                              ([occupied], 'memory_occupied')):
            with self.subTest(code=code), \
                 patch.object(admit, 'read', side_effect=self._read), \
                 patch.object(admit, 'sha', return_value='a' * 64), \
                 patch.object(admit.subprocess, 'check_output', side_effect=outputs), \
                 self.assertRaisesRegex(ValueError, code):
                admit.exact_complete_and_free_gpus()

    def test_incomplete_prior_study_cannot_reach_GPU_query(self):
        def incomplete(path):
            value = self._read(path)
            return {**value, 'stage': 'running'} if path.name == 'status.json' else value
        with patch.object(admit, 'read', side_effect=incomplete), \
             patch.object(admit.subprocess, 'check_output') as GPU_query, \
             self.assertRaisesRegex(ValueError, 'prior_complete'):
            admit.exact_complete_and_free_gpus()
        GPU_query.assert_not_called()

    def test_prompt_pin_rejects_modified_constants(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'constant.py'
            path.write_text('BR_PROMPT_TEMPLATE = "changed {} {}"\n')
            with self.assertRaisesRegex(ValueError, 'prompt_constants_changed'):
                admit.fixed_prompts(path)

    def test_failure_export_has_only_sanitized_source_locations(self):
        secret = '/private/TRAIN-id/video.mp4 hidden-question-text'
        try:
            raise ValueError(secret)
        except ValueError as error:
            public = admit.safe_failure(error)
        self.assertNotIn(secret, json.dumps(public))
        self.assertEqual(public['error_code'], 'private_detail_not_exported')
        self.assertTrue(public['sanitized_source_stack'])
        for frame in public['sanitized_source_stack']:
            self.assertEqual(set(frame), {'source_basename', 'function', 'line'})
            self.assertNotIn('/', frame['source_basename'])

    def test_failure_private_details_and_public_stage_are_separate(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(admit, '_OUTPUT', Path(tmp)), \
             contextlib.redirect_stdout(io.StringIO()) as stdout:
            admit.stage('wrapper-cold', 'none', 'mc')
            secret = '/private/TRAIN-id/video.mp4 hidden-question-text'
            try:
                raise ValueError(secret)
            except ValueError as error:
                admit.persist_failure(error)
            public = json.loads((Path(tmp) / 'failure-public.json').read_text())
            private = json.loads((Path(tmp) / 'PRIVATE-failure.json').read_text())
            self.assertEqual(private['message'], secret)
            self.assertIn(secret, private['traceback'])
            self.assertNotIn(secret, json.dumps(public))
            self.assertNotIn(secret, stdout.getvalue())
            self.assertEqual(public['last_execution_stage'],
                {'stage': 'wrapper-cold', 'subject': 'none', 'case': 'mc'})
            with self.assertRaises(ValueError):
                admit.stage(secret)


if __name__ == '__main__':
    unittest.main()
