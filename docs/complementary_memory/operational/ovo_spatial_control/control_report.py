"""Complete-cohort matched spatial control, with technical-only smoke output."""
import json
import time
from pathlib import Path

import numpy as np
from trace_vl.core_vlm.data import sha256
from trace_vl.core_vlm.official_ovo import summarize
from trace_vl.core_vlm.prepare import digest, write_json
from trace_vl.core_vlm.score_ovo import BACKWARD, REALTIME


def read(path):
    return json.loads(Path(path).read_text())


def report(root, *, smoke):
    inputs = read(root / 'inputs.json')
    assert inputs['id'] == digest({k: v for k, v in inputs.items() if k != 'id'})
    base = Path(inputs['reference_root'])
    data = read(base / 'data.json')
    assert data['id'] == inputs['reference_data_id'] and sha256(base / 'data.json') == inputs['reference_data_sha256']
    sources = {s['source_key']: s for s in data['sources']}
    expected = {q['id']: (s, q) for s in data['sources'] for q in s['queries']}
    ids = inputs['smoke_ids'] if smoke else [q['id'] for q in inputs['selected']]
    assert len(set(ids)) == len(ids)
    mode = 'smoke' if smoke else 'full'
    paths = list((root / mode / 'questions').glob('*.json'))
    assert len(paths) == len(ids)
    questions, rows, receipts, source_cost = [], [], {}, {}
    for key in ids:
        source, question = expected[key]
        path = root / mode / 'questions' / f'{digest(key)}.json'
        row = read(path)
        assert row['completed'] and row['inputs'] == inputs['id'] and row['id'] == key
        assert row['source_key'] == source['source_key'] and row['video_sha256'] == source['video_sha256']
        n = question['planned_encoder_calls']
        assert row['frame_indices'] == source['indices'][2*max(0, n-2):2*n]
        assert row['times'] == source['times'][max(0, n-2):n]
        assert max(t for pair in row['times'] for t in pair) <= question['query_time']
        assert row['dense_reproduced'] and row['next_position_equal']
        assert set(row['predictions']) == {'dense2', 'pool2'}
        assert row['streams']['dense2']['next_position'] == row['streams']['pool2']['next_position']
        assert row['visual_tokens']['pool2'] == 16 * len(row['times'])
        assert row['visual_tokens']['dense2'] >= row['visual_tokens']['pool2']
        reference = read(base / 'full/original/questions' / f'{digest(key)}.json')
        assert row['predictions']['dense2'] == reference['predictions']['native_recent2']
        assert row['question_prompt_sha256'] == reference['question_prompt_sha256']
        if not smoke:
            old = root / 'smoke/questions' / path.name
            if old.exists():
                early = read(old)
                assert row['decoded_rgb_sha256'] == early['decoded_rgb_sha256']
                assert row['predictions'] == early['predictions']
        for generation in row['predictions'].values():
            assert isinstance(generation['response'], str) and generation['predicted_tokens'] <= 16
        source_cost.setdefault(source['source_key'], row['source_decode_seconds'])
        assert source_cost[source['source_key']] == row['source_decode_seconds']
        questions.append(question)
        rows.append(row)
        receipts[str(path)] = sha256(path)
    decode = sum(source_cost.values())
    compute = sum(row['seconds'] for row in rows)
    technical = {'inputs': inputs['id'], 'questions': len(ids), 'sources': len(source_cost),
                 'dense_reproduced': len(rows), 'source_decode_seconds': decode,
                 'question_compute_seconds': compute,
                 'peak_allocated_gib': max(row['peak_allocated_gib'] for row in rows),
                 'receipt_sha256': receipts}
    if smoke:
        smoke_steps = sum(sources[k]['steps'] for k in source_cost)
        full_steps = sum(sources[k]['steps'] for k in {q['source_key'] for q in inputs['selected']})
        estimate = (decode * full_steps / smoke_steps + compute * len(inputs['selected']) / len(rows)) / 4
        technical.update(passed=True, planning_full_seconds=estimate, score_summary_withheld=True,
                         planning_note='Smoke-weighted decode/QA estimate; model startup and grouping affect time.')
        write_json(root / 'smoke-ok.json', technical)
        return technical
    assert len(rows) == 674 and len(source_cost) == 260
    values, scores = {}, {}
    for policy in ('dense2', 'pool2'):
        predictions = [{'id': row['id'], 'response': row['predictions'][policy]['response']} for row in rows]
        summary = summarize(questions, predictions)
        summary.pop('upstream_results')
        scores[policy] = summary
        values[policy] = np.asarray([[int(chr(65+q['answer']) in p['response']),
                                     int(chr(65+q['answer']) == p['response'].strip())]
                                    for q, p in zip(questions, predictions, strict=True)])
    tasks = BACKWARD + REALTIME
    clusters = {}
    for i, row in enumerate(rows):
        clusters.setdefault(row['video_sha256'], []).append(i)
    groups = list(clusters.values())
    counts = np.array([[sum(questions[i]['task'] == task for i in group) for task in tasks] for group in groups])
    difference = values['pool2'] - values['dense2']
    sums = np.asarray([[difference[[i for i in group if questions[i]['task'] == task]].sum(0)
                        for task in tasks] for group in groups])
    sample = np.random.default_rng(7).integers(0, len(groups), size=(10000, len(groups)))
    denominators = counts[sample].sum(1)
    assert (denominators > 0).all()
    draws = sums[sample].sum(1) / denominators[:, :, None]
    point = sums.sum(0) / counts.sum(0)[:, None]
    contrast = {}
    for col, metric in enumerate(('upstream', 'strict')):
        contrast[metric] = {}
        for category, selected in (('backward', slice(0, 3)), ('realtime', slice(3, 9))):
            estimate = 100 * point[selected, col].mean()
            samples = 100 * draws[:, selected, col].mean(1)
            contrast[metric][category] = {'delta_pp': float(estimate),
                                         'ci95_pp': np.quantile(samples, [.025, .975]).tolist()}
        samples = 50 * (draws[:, :3, col].mean(1) + draws[:, 3:, col].mean(1))
        estimate = 50 * (point[:3, col].mean() + point[3:, col].mean())
        contrast[metric]['MC_two_category_average'] = {'delta_pp': float(estimate),
                                                      'ci95_pp': np.quantile(samples, [.025, .975]).tolist()}
    result = {**technical, 'completed': True, 'completed_unix': time.time(), 'scores': scores,
              'pool2_minus_dense2': contrast, 'exact_byte_clusters': len(clusters),
              'official_overall': None, 'scope': 'Post-hoc spatial representation control on reused OVO dev; '
                   'same frames/weights/prompt/fresh state/positions, different visual token counts; no training.'}
    write_json(root / 'report.json', result)
    return result
