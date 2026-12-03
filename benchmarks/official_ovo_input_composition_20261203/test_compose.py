"""A100 stdlib contracts with synthetic IDs; no media/project/model imports."""
import copy
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

from compose import (ANNOTATION_SHA, CORE_POLICY, ORDINARY_CLOCK_SHA, ORDINARY_PRODUCER_SHA,
                     SOURCE_SNAPSHOT_SHA, digest, immutable, receipt_and_snapshot, sha,
                     validate_descriptor_binding, validate_partition)


class Contracts(unittest.TestCase):
    def populations(self):
        ids = [str(index) for index in range(3035)]
        ordinary = {key: {'status': 'qualified' if i < 3033 else 'pending_original_source_hold'}
                    for i, key in enumerate(ids)}
        held = {key: {'status': 'pending_not_run' if i < 3033 else 'qualified'} for i, key in enumerate(ids)}
        return ids, ordinary, held

    def test_exact_complementary3033_plus2(self):
        ids, ordinary, held = self.populations()
        a, b = validate_partition(ids, ordinary, held)
        self.assertEqual((len(a), len(b), len(a | b)), (3033, 2, 3035))

    def test_missing_or_duplicate_original_decisions_rejected(self):
        ids, ordinary, held = self.populations()
        with self.assertRaisesRegex(ValueError, 'exact3035_original_decision_IDs_required'):
            validate_partition(ids[:-1], ordinary, held)
        with self.assertRaisesRegex(ValueError, 'exact3035_original_decision_IDs_required'):
            validate_partition(ids[:-1] + [ids[0]], ordinary, held)

    def test_overlapping_or_unqualified_held_input_rejected(self):
        ids, ordinary, held = self.populations()
        held['0']['status'] = 'qualified'
        held['3034']['status'] = 'pending_not_run'
        with self.assertRaisesRegex(ValueError, 'ordinary_and_held_partitions'):
            validate_partition(ids, ordinary, held)

    def test_old_hold_cannot_be_waived_in_ordinary_snapshot(self):
        ids, ordinary, held = self.populations()
        ordinary['3034']['status'] = 'qualified'
        with self.assertRaisesRegex(ValueError, 'ordinary_and_held_partitions'):
            validate_partition(ids, ordinary, held)

    def ordinary_root(self, folder):
        root = Path(folder)
        binding = {'annotation_sha256': ANNOTATION_SHA, 'source_snapshot_sha256': SOURCE_SNAPSHOT_SHA,
                   'producer_sha256': ORDINARY_PRODUCER_SHA, 'admission_sha256': ORDINARY_CLOCK_SHA,
                   'runtime_id': 'a' * 64}
        immutable(root / 'private/production-binding.private.json', binding)
        _ids, snapshot, _held = self.populations()
        snapshot_path = root / 'private' / ('decisions-' + digest(snapshot) + '.private.json')
        immutable(snapshot_path, snapshot)
        receipt = {'complete_population_retained': True, 'anonymous': True, 'policy': CORE_POLICY,
            'source_or_decision_exclusions': 0, 'original_source_holds_waived': False,
            'models_or_GPUs_used': False, 'official_quality_result': False,
            'population': {'counts': {'decisions': 3035, 'sources': 644}},
            'status_counts': {'qualified': 3033, 'pending_original_source_hold': 2},
            'all_official_clips_qualified': False, 'all_ordinary_source_clips_qualified': True,
            'ordinary_source_decisions': 3033, 'producer_sha256': ORDINARY_PRODUCER_SHA,
            'admission_sha256': ORDINARY_CLOCK_SHA, 'runtime_id': 'a' * 64,
            'binding_sha256': digest(binding), 'private_decision_snapshot_sha256': sha(snapshot_path)}
        path = root / 'export' / ('production-receipt-' + digest(receipt) + '.json')
        immutable(path, receipt)
        immutable(root / 'status.json', {'receipt_filename': path.name, 'receipt_sha256': sha(path),
                                         'status_counts': receipt['status_counts']})
        return root, path, snapshot_path

    def test_complete_receipt_and_private_snapshot_match(self):
        with tempfile.TemporaryDirectory() as folder:
            root, _receipt, _snapshot = self.ordinary_root(folder)
            _a, _b, snapshot, _evidence = receipt_and_snapshot(root, held=False)
            self.assertEqual(len(snapshot), 3035)

    def test_changed_receipt_bytes_or_private_snapshot_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root, receipt, snapshot = self.ordinary_root(folder)
            receipt.write_text(receipt.read_text() + ' ')
            with self.assertRaisesRegex(ValueError, 'actual_production_receipt_bytes_changed'):
                receipt_and_snapshot(root, held=False)
            receipt.write_text(receipt.read_text()[:-1])
            snapshot.write_text(snapshot.read_text() + ' ')
            with self.assertRaisesRegex(ValueError, 'exact_private_decision_snapshot_required'):
                receipt_and_snapshot(root, held=False)

    def test_resumed_descriptor_wrong_decision_work_or_producer_rejected(self):
        decision = SimpleNamespace(decision_id='synthetic')
        clip, work, clock = Path('/tmp/synthetic-clip'), Path('/tmp/synthetic-work'), Path('/tmp/synthetic-clock')
        value = {'purpose': 'benchmark', 'decision_id': 'synthetic', 'producer_sha256': 'producer',
            'clip_creation_source_sha256': 'producer', 'artifacts': {
                'clip': {'path': str(clip.resolve()), 'sha256': 'encoded'},
                'receipt': {'path': str((work / 'clip-receipt.private.json').resolve())},
                'clock_admission': {'path': str(clock.resolve())}}}
        validate_descriptor_binding(value, decision, clip, work, clock, 'producer', {'encoded_sha256': 'encoded'})
        for key, replacement in (('decision_id', 'other'), ('producer_sha256', 'other')):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'resumed_descriptor_binding_differs'):
                validate_descriptor_binding({**value, key: replacement}, decision, clip, work, clock, 'producer', {'encoded_sha256': 'encoded'})
        bad = copy.deepcopy(value)
        bad['artifacts']['receipt']['path'] = '/tmp/unbound-work'
        with self.assertRaisesRegex(ValueError, 'resumed_descriptor_binding_differs'):
            validate_descriptor_binding(bad, decision, clip, work, clock, 'producer', {'encoded_sha256': 'encoded'})


if __name__ == '__main__':
    unittest.main()
