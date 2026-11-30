"""Exercise the actual deployment reducer on complete synthetic result files."""
import importlib.util
import json
import os
from pathlib import Path

import pytest

from trace_vl.core_vlm.prepare import digest
from trace_vl.core_vlm.score_ovo import BACKWARD, REALTIME


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    path = Path(os.environ.get('TRACE_OVO_NATIVE_REPORT', str(Path(__file__).parents[1]
                / 'docs/complementary_memory/operational/ovo_native_baselines/native_report.py')))
    spec = importlib.util.spec_from_file_location('ovo_report_under_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sources = []

    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    for index in range(4):
        queries = [{'id': f'{index}-{task}', 'video': f'{index}.mp4', 'task': task,
                    'question': 'Choose?', 'options': ['correct', 'wrong'], 'answer': 0,
                    'query_time': 2., 'planned_encoder_calls': 2} for task in (*BACKWARD, *REALTIME)]
        sources.append({'source_key': str(index), 'video_sha256': f'bytes{index}', 'steps': 2, 'queries': queries})
        for variant in module.VARIANTS:
            folder = tmp_path / 'full' / variant
            write(folder / 'sources' / f'{index}.json', {
                'completed': True, 'inputs': 'fixture', 'source_key': str(index),
                'video_sha256': f'bytes{index}', 'steps': 2, 'questions': len(queries),
                'decoded_lineage_sha256': f'rgb{index}', 'seconds': 1., 'peak_allocated_gib': 2.,
                'parity': {'exact_packing': True, 'max_full_vocabulary_logit_gap': 0.}})
            response = {'original': 'B', 'plain': 'A', 'reservoir64': 'Answer: A'}[variant]
            for query in queries:
                write(folder / 'questions' / f"{digest(query['id'])}.json", {
                    'completed': True, 'inputs': 'fixture', 'variant': variant, 'id': query['id'],
                    'source_key': str(index), 'video_sha256': f'bytes{index}', 'steps_seen': 2,
                    'query_time': 2., 'last_frame_time': 1.5, 'live_KV_values_unchanged': True,
                    'stream': {'kv_steps': 2}, 'predictions': {p: {'response': response, 'predicted_tokens': 3}
                                                             for p in module.POLICIES}})
    data = {'sources': sources, 'scope': 'synthetic reducer fixture'}
    monkeypatch.setattr(module, 'load', lambda _: ({'id': 'fixture'}, data))
    return module, tmp_path


def test_task_macros_cluster_intervals_and_ambiguous_generation(prepared):
    module, root = prepared
    value = module.report(root, smoke=False)
    assert value['questions_per_model'] == 36 and value['exact_byte_clusters'] == 4
    assert value['official_overall'] is None and len(value['prediction_receipt_sha256']) == 120
    scores = value['scores']['reservoir64']['reservoir40']['category_macros']
    assert scores['backward'] == {'upstream_percent': 100., 'strict_percent': 0.}
    paired = value['exploratory_paired_comparisons']['plain/reservoir40_minus_original/reservoir40']
    assert paired['strict']['MC_two_category_average'] == {'delta_pp': 100., 'ci95_pp': [100., 100.]}
    paired = value['exploratory_paired_comparisons']['reservoir64/reservoir40_minus_plain/reservoir40']
    assert paired['strict']['backward'] == {'delta_pp': -100., 'ci95_pp': [-100., -100.]}


def test_missing_result_cannot_be_scored(prepared):
    module, root = prepared
    next((root / 'full/plain/questions').glob('*.json')).unlink()
    with pytest.raises(AssertionError):
        module.report(root, smoke=False)


def test_cross_model_pixel_mismatch_cannot_be_scored(prepared):
    module, root = prepared
    path = root / 'full/plain/sources/0.json'
    value = json.loads(path.read_text())
    value['decoded_lineage_sha256'] = 'different'
    path.write_text(json.dumps(value))
    with pytest.raises(AssertionError):
        module.report(root, smoke=False)
