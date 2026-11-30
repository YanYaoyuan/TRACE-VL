"""Frozen TRAIN gate transfer to complete, reused OVO MC development data."""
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
    assert sha256(base / 'data.json') == inputs['reference_data_sha256']
    data = read(base / 'data.json')
    assert data['id'] == inputs['reference_data_id']
    sources = [s for s in data['sources'] if not smoke or s['source_key'] in inputs['smoke_sources']]
    keys = {s['source_key'] for s in sources}
    mode = 'smoke' if smoke else 'full'
    assert len(list((root / mode / 'sources').glob('*.json'))) == len(keys)
    rows, questions, audits, receipts = [], [], [], {}
    for source in sources:
        path = root / mode / 'sources' / f"{source['source_key']}.json"
        audit = read(path)
        assert audit['completed'] and audit['inputs'] == inputs['id']
        assert audit['source_key'] == source['source_key'] and audit['video_sha256'] == source['video_sha256']
        assert len(audit['questions']) == len(source['queries'])
        by_id = {q['id']: q for q in audit['questions']}
        assert set(by_id) == {q['id'] for q in source['queries']}
        for question in source['queries']:
            row = by_id[question['id']]
            assert row['completed'] and row['inputs'] == inputs['id']
            assert row['steps_seen'] == question['planned_encoder_calls']
            assert set(row['predictions']) == {'recent', 'history', 'gate'}
            old = base / 'full/original/questions' / f"{digest(question['id'])}.json"
            original = read(old)
            assert row['predictions']['recent'] == original['predictions']['native_recent2']
            assert row['predictions']['history'] == original['predictions']['reservoir40']
            branch = 'history' if row['decision']['use_history'] else 'recent'
            assert row['predictions']['gate'] == row['predictions'][branch]
            assert all(isinstance(p['response'], str) and p['predicted_tokens'] <= 16
                       for p in row['predictions'].values())
            rows.append(row)
            questions.append(question)
        audits.append(audit)
        receipts[str(path)] = sha256(path)
    technical = {'inputs': inputs['id'], 'questions': len(rows), 'sources': len(sources),
                 'exact_recent_reproductions': len(rows), 'exact_history_reproductions': len(rows),
                 'source_receipts': receipts,
                 'costs': {'source_seconds': sum(a['seconds'] for a in audits),
                           'steps': sum(s['steps'] for s in sources),
                           'peak_allocated_gib': max(a['peak_allocated_gib'] for a in audits)}}
    if smoke:
        estimate = technical['costs']['source_seconds'] / technical['costs']['steps'] * data['total_steps'] / 4
        technical.update(passed=True, score_summary_withheld=True, planning_full_seconds=1.2*estimate+180)
        write_json(root / 'smoke-ok.json', technical)
        return technical
    assert len(rows) == 674 and len(sources) == 260
    scores, values = {}, {}
    for arm in ('recent', 'history', 'gate', 'entropy'):
        predictions = [{'id': row['id'], 'response': row['predictions'][
            ('history' if row['entropy_use_history'] else 'recent') if arm == 'entropy' else arm]['response']}
                       for row in rows]
        summary = summarize(questions, predictions)
        exports = summary.pop('upstream_results')
        (root / 'official-format').mkdir(exist_ok=True)
        write_json(root / 'official-format' / f'{arm}.private.json', exports)
        scores[arm] = summary
        values[arm] = np.asarray([[int(chr(65+q['answer']) in p['response']),
                                  int(chr(65+q['answer']) == p['response'].strip())]
                                 for q, p in zip(questions, predictions, strict=True)])
    tasks = (*BACKWARD, *REALTIME)
    clusters = {}
    source_hash = {s['source_key']: s['video_sha256'] for s in sources}
    for i, row in enumerate(rows):
        clusters.setdefault(source_hash[row['source_key']], []).append(i)
    groups = list(clusters.values())
    counts = np.asarray([[sum(questions[i]['task'] == t for i in group) for t in tasks] for group in groups])
    sample = np.random.default_rng(7).integers(0, len(groups), size=(10000, len(groups)))
    denominators = counts[sample].sum(1)
    assert (denominators > 0).all()
    contrasts = {}
    for first, second in (('gate', 'recent'), ('gate', 'history'), ('entropy', 'recent')):
        difference = values[first] - values[second]
        sums = np.asarray([[difference[[i for i in group if questions[i]['task'] == task]].sum(0)
                            for task in tasks] for group in groups])
        point = sums.sum(0) / counts.sum(0)[:, None]
        draws = sums[sample].sum(1) / denominators[:, :, None]
        result = {}
        for col, metric in enumerate(('upstream', 'strict')):
            result[metric] = {}
            for category, selected in (('backward', slice(0, 3)), ('realtime', slice(3, 9))):
                samples = 100 * draws[:, selected, col].mean(1)
                result[metric][category] = {'delta_pp': float(100*point[selected, col].mean()),
                    'ci95_pp': np.quantile(samples, [.025, .975]).tolist(),
                    'ci97_5_pp': np.quantile(samples, [.0125, .9875]).tolist()}
            samples = 50*(draws[:, :3, col].mean(1)+draws[:, 3:, col].mean(1))
            result[metric]['MC_two_category_average'] = {
                'delta_pp': float(50*(point[:3, col].mean()+point[3:, col].mean())),
                'ci95_pp': np.quantile(samples, [.025, .975]).tolist()}
        contrasts[f'{first}_minus_{second}'] = result
    result = {**technical, 'completed': True, 'completed_unix': time.time(), 'scores': scores,
              'contrasts': contrasts, 'gate_history_questions': sum(r['decision']['use_history'] for r in rows),
              'gate_history_by_task': {t: sum(r['decision']['use_history'] for q, r in zip(questions, rows, strict=True)
                                             if q['task'] == t) for t in tasks},
              'exact_byte_clusters': len(clusters), 'official_overall': None,
              'bootstrap': {'draws': 10000, 'seed': 7, 'clusters': 'exact video bytes'},
              'primary': 'Gate-minus-dense recent backward and realtime task macros, co-reported with97.5% pointwise intervals; no validation/public-data gate refitting.',
              'scope': 'Frozen TRAIN-only utility gate transfer to reused674-question nine-MC-task OVO development subset. No FAR or official overall. Raw full-vocabulary generation, original4B frozen; history source-hashed memoryseed differs fromconstant TRAIN17.'}
    write_json(root / 'report.json', result)
    return result
