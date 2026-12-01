"""Synthetic producer unit contracts. Authored only; run on A100, not authoring PC."""
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

_SPEC = importlib.util.spec_from_file_location('engineering_clip_producer', Path(__file__).with_name('producer.py'))
producer = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(producer)


class ProducerContracts(unittest.TestCase):
    def test_decimal_pts_comparison_is_exact(self):
        self.assertEqual(producer._number('0.125000', 'bad'), Fraction(1, 8))
        self.assertEqual(producer._number('1/30', 'bad'), Fraction(1, 30))
        self.assertNotEqual(producer._number('0.033333', 'bad'), Fraction(1, 30))
        self.assertEqual(producer._seconds(Fraction(1, 8)), '0.125')

    def test_invalid_numbers_fail_closed(self):
        for value in (None, True, False, 'nan', 'inf', '-inf', 'N/A', '0/0'):
            with self.subTest(value=value), self.assertRaises(producer.TechnicalError):
                producer._number(value, 'bad_pts')

    def test_selector_is_train_only_sorted_unique_and_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / 'train.jsonl'
            rows = [{'id': f'{i:03d}', 'video': f'v{i}.mp4', 'split': 'train',
                     'answer': {'unconsulted': i}} for i in range(10)]
            rows += [{'id': '000-duplicate-video', 'video': 'v0.mp4', 'split': 'train'},
                     {'id': '-earlier-heldout', 'video': 'heldout.mp4', 'split': 'val'}]
            manifest.write_text('\n'.join(json.dumps(row) for row in reversed(rows)))
            result = producer._candidates(manifest)
            self.assertEqual(result, [Path(tmp) / f'v{i}.mp4' for i in range(8)])
            for row in rows:
                row['answer'] = 'changed label; must not change fixture'
            manifest.write_text('\n'.join(json.dumps(row) for row in rows))
            self.assertEqual(producer._candidates(manifest), result)

    def test_selector_rejects_duplicate_train_ids_or_empty_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / 'train.jsonl'
            for rows in ([{'id': 'same', 'video': 'a', 'split': 'train'},
                          {'id': 'same', 'video': 'b', 'split': 'train'}],
                         [{'id': 'x', 'video': 'a', 'split': 'val'}]):
                manifest.write_text('\n'.join(json.dumps(row) for row in rows))
                with self.assertRaises(producer.TechnicalError):
                    producer._candidates(manifest)

    def test_probe_rejects_duplicate_or_nonfinite_actual_pts(self):
        stream = {'width': 64, 'height': 64, 'avg_frame_rate': '30/1'}
        for pts in (['0', '0'], ['0.1', '0'], ['0', 'nan']):
            payload = {'streams': [stream],
                       'frames': [{'best_effort_timestamp_time': value} for value in pts]}
            with patch.object(producer, '_run', return_value=json.dumps(payload)):
                with self.assertRaises(producer.TechnicalError):
                    producer._probe(Path('/synthetic'), Path('/unused'), 'probe', 1.)

    def test_pts_mismatch_never_publishes_qualification(self):
        metadata = {'streams': [{'duration': '2', 'time_base': '1/4'}]}
        source_pts = [Fraction(i, 4) for i in range(8)]
        clip_pts = source_pts[:-1] + [Fraction(1750001, 1000000)]
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(producer, '_sha', return_value='a' * 64), \
                 patch.object(producer, '_probe', side_effect=[(metadata, source_pts), (metadata, clip_pts)]), \
                 patch.object(producer, '_run', return_value=''), \
                 patch.object(producer, '_write_new') as write:
                with self.assertRaisesRegex(producer.TechnicalError, 'not_exact_source_prefix'):
                    producer._one(Path('/synthetic'), Path(tmp) / 'candidate', 1., 'b' * 64)
                write.assert_not_called()


if __name__ == '__main__':
    unittest.main()
