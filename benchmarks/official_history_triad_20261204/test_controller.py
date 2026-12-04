"""Stdlib orchestration contracts, authored for A100 CPU execution only."""
import copy
import unittest
from unittest.mock import patch

import controller as c
from run_benchmark import validate_full_replay, validate_run


class Contracts(unittest.TestCase):
    def test_busy_or_low_memory_GPUs_are_never_taken_over(self):
        devices = '\n'.join(f'{index}, 40960, NVIDIA A100' for index in range(4))
        self.assertTrue(c.gpu_snapshot(devices, '')['idle'])
        self.assertFalse(c.gpu_snapshot(devices, '12345\n')['idle'])
        self.assertFalse(c.gpu_snapshot(devices.replace('40960', '10000', 1), '')['idle'])
        self.assertEqual(c.gpu_snapshot(devices, '12345')['unowned_processes_stopped'], 0)

    def test_each_arm_admission_binds_all13_fresh_caches_and_package(self):
        for arm, subject in c.SUBJECTS.items():
            value = {'complete': True, 'passed': True, 'engineering_only': True, 'arm': arm, 'subject': subject,
                'package_sha256': 'package', 'protocol_sha256': 'protocol', 'fresh_cache_events': 13,
                'A_B_A_isolation_exact': True, 'cases': [{'passed': True}] * 4,
                'benchmark_questions_read': 0, 'quality_scored': False}
            c.validate_admission(value, 'package', 'protocol', arm)
            for field, replacement in (('fresh_cache_events', 12), ('package_sha256', 'wrong'),
                                       ('subject', 'grid_grid'), ('arm', 'foreign'), ('quality_scored', True)):
                with self.subTest(arm=arm, field=field), self.assertRaisesRegex(ValueError, 'actual_arm13_cache_TRAIN_admission_required'):
                    c.validate_admission({**value, field: replacement}, 'package', 'protocol', arm)

    def test_old9105_and_completed_GG3035_baselines_are_immutable(self):
        baseline = {'old9105': {'subjects': {'grid_full': {'units': {'one': 'old-raw'}}}},
                    'GG': {'units': {'one': 'compressed-raw'}, 'final_report_sha256': 'complete'}}
        with patch.object(c, 'snapshot_baselines', return_value=baseline):
            c.validate_snapshot(copy.deepcopy(baseline))
            for branch in ('old9105', 'GG'):
                changed = copy.deepcopy(baseline)
                if branch == 'GG':
                    changed['GG']['units']['one'] = 'modified'
                else:
                    changed['old9105']['subjects']['grid_full']['units']['one'] = 'modified'
                with self.subTest(branch=branch), self.assertRaisesRegex(ValueError, 'old9105_or_GG3035_raw_or_reports_changed'):
                    c.validate_snapshot(changed)

    def test_foreign_arm_or_baseline_cannot_resume_another_triad_run(self):
        ids = [str(index) for index in range(3035)]
        for arm, subject in c.SUBJECTS.items():
            run = {'policy': c.TRIAD_RUN_POLICY, 'arm': arm, 'subject': subject, 'package_sha256': 'package',
                'protocol_sha256': 'protocol', 'admission_sha256': 'admission', 'ids': ids,
                'input_manifest_sha256': c.MANIFEST_SHA, 'baseline_snapshot_sha256': 'baseline',
                'posthoc_supplemental_control': True, 'new_training': False}
            run['id'] = c.digest(run)
            validate_run(run, 'package', 'protocol', 'admission', ids, arm, 'baseline')
            for field, replacement in (('subject', 'grid_grid'), ('arm', 'other'),
                                       ('input_manifest_sha256', 'other-input'), ('baseline_snapshot_sha256', 'changed')):
                bad = {**run, field: replacement}
                bad['id'] = c.digest({key: value for key, value in bad.items() if key != 'id'})
                with self.subTest(arm=arm, field=field), self.assertRaisesRegex(ValueError, 'same_frozen_history_triad_run_identity_required'):
                    validate_run(bad, 'package', 'protocol', 'admission', ids, arm, 'baseline')

    def test_full_replay_requires_raw_tokens_EOS_response_and_input_exact(self):
        previous = {'request_id': 'fixture', 'raw_response': 'answer',
            'generation': {'response': 'answer', 'token_ids': [42], 'eos': True, 'truncated': False,
                           'stop_reason': 'eos', 'stop_token_id': 99, 'predicted_tokens': 2, 'max_new_tokens': 8},
            'descriptor_sha256': 'descriptor', 'encoded_clocks': {'annotation_time': 3.1},
            'observation': {'frame_indices': [0, 1, 3, 4]}}
        validate_full_replay(copy.deepcopy(previous), previous)
        for field, replacement in (('raw_response', 'cleaned answer'),
                ('generation', {**previous['generation'], 'token_ids': [42, 40]}),
                ('descriptor_sha256', 'other'), ('encoded_clocks', {'annotation_time': 4.0}),
                ('observation', {'frame_indices': [0, 1, 2, 4]})):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'full_timed_replay_must_exactly_match_saved_GF_generation_and_inputs'):
                validate_full_replay({**previous, field: replacement}, previous)

    def test_empty_equal_replay_objects_are_not_evidence(self):
        with self.assertRaisesRegex(ValueError, 'full_timed_replay_must_exactly_match_saved_GF_generation_and_inputs'):
            validate_full_replay({}, {})


if __name__ == '__main__':
    unittest.main()
