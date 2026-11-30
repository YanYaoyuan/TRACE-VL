"""Complete-coverage generative reports; smoke returns technical checks only."""
import json
import time
from pathlib import Path

import numpy as np

from trace_vl.core_vlm.data import sha256
from trace_vl.core_vlm.official_ovo import summarize
from trace_vl.core_vlm.ovo_native_eval import POLICIES, VARIANTS, load, read
from trace_vl.core_vlm.prepare import digest, write_json
from trace_vl.core_vlm.score_ovo import BACKWARD, REALTIME


def report(root, *, smoke):
    inputs, data = load(root)
    sources = [s for s in data['sources'] if not smoke or s['source_key'] in data['smoke_sources']]
    questions = [q for s in sources for q in s['queries']]
    mode = 'smoke' if smoke else 'full'
    receipts, audits, rows = {}, {}, {}
    lineages = {}
    for variant in VARIANTS:
        directory = root / mode / variant
        assert len(list((directory / 'sources').glob('*.json'))) == len(sources)
        assert len(list((directory / 'questions').glob('*.json'))) == len(questions)
        audits[variant], rows[variant] = [], {}
        for source in sources:
            path = directory / 'sources' / f"{source['source_key']}.json"
            audit = read(path)
            assert audit['completed'] and audit['inputs'] == inputs['id']
            assert audit['source_key'] == source['source_key'] and audit['steps'] == source['steps']
            assert audit['questions'] == len(source['queries'])
            assert audit['video_sha256'] == source['video_sha256']
            assert audit['parity']['exact_packing'] and audit['parity']['max_full_vocabulary_logit_gap'] <= .5
            if smoke:
                assert audit['parity']['full_greedy_sequence_equal']
            key = source['source_key']
            if key in lineages:
                assert lineages[key] == audit['decoded_lineage_sha256']
            lineages[key] = audit['decoded_lineage_sha256']
            receipts[str(path)] = sha256(path)
            audits[variant].append(audit)
            for q in source['queries']:
                path = directory / 'questions' / f"{digest(q['id'])}.json"
                row = read(path)
                assert row['completed'] and row['inputs'] == inputs['id'] and row['variant'] == variant
                assert row['id'] == q['id'] and row['source_key'] == key
                assert row['steps_seen'] == q['planned_encoder_calls']
                assert row['query_time'] == q['query_time'] and row['last_frame_time'] <= q['query_time']
                assert row['video_sha256'] == source['video_sha256'] and row['live_KV_values_unchanged']
                assert row['stream']['kv_steps'] <= 40 and set(row['predictions']) == set(POLICIES)
                assert all(isinstance(p['response'], str) and p['predicted_tokens'] <= 16
                           for p in row['predictions'].values())
                rows[variant][q['id']] = row
                receipts[str(path)] = sha256(path)
    costs = {v: {'source_seconds': sum(a['seconds'] for a in aa),
                 'steps': sum(a['steps'] for a in aa),
                 'peak_allocated_gib': max(a['peak_allocated_gib'] for a in aa)} for v, aa in audits.items()}
    if smoke:
        estimate = sum(c['source_seconds'] / c['steps'] * data['total_steps'] for c in costs.values()) / 4
        result = {'passed': True, 'inputs': inputs['id'], 'sources_per_model': len(sources),
                  'questions_per_model': len(questions), 'models': list(VARIANTS), 'costs': costs,
                  'planning_full_seconds': estimate, 'planning_note': 'Step-weighted smoke estimate; model startup, '
                      'query density and stream-length differences may change elapsed time. Smoke includes extra parity.',
                  'score_summary_withheld': True, 'receipt_sha256': receipts}
        write_json(root / 'smoke-ok.json', result)
        return result
    scores, values = {}, {}
    for variant in VARIANTS:
        scores[variant] = {}
        for policy in POLICIES:
            predictions = [{'id': q['id'], 'response': rows[variant][q['id']]['predictions'][policy]['response']}
                           for q in questions]
            summary = summarize(questions, predictions)
            exports = summary.pop('upstream_results')
            write_json(root / 'official-format' / f'{variant}-{policy}.private.json', exports)
            scores[variant][policy] = summary
            values[variant, policy] = np.asarray([
                [int(chr(65 + q['answer']) in p['response']), int(chr(65 + q['answer']) == p['response'].strip())]
                for q, p in zip(questions, predictions, strict=True)])
    clusters, tasks = {}, (*BACKWARD, *REALTIME)
    for i, q in enumerate(questions):
        checksum = rows['original'][q['id']]['video_sha256']
        clusters.setdefault(checksum, []).append(i)
    groups = list(clusters.values())
    counts = np.array([[sum(questions[i]['task'] == t for i in g) for t in tasks] for g in groups])
    sample = np.random.default_rng(7).integers(0, len(groups), size=(10000, len(groups)))
    denominators = counts[sample].sum(1)
    assert (denominators > 0).all(), 'bootstrap replicate lacks a required MC task'
    contrasts = {}
    pairs = [('reservoir64', 'reservoir40', 'plain', 'reservoir40'),
             ('plain', 'reservoir40', 'original', 'reservoir40')]
    pairs += [(v, 'reservoir40', v, 'native_recent2') for v in VARIANTS]
    for a, ap, b, bp in pairs:
        difference = values[a, ap] - values[b, bp]
        per_cluster = np.stack([np.stack([difference[[i for i in g if questions[i]['task'] == t]].sum(0)
                                          for t in tasks]) for g in groups])
        draws = per_cluster[sample].sum(1) / denominators[:, :, None]
        point = per_cluster.sum(0) / counts.sum(0)[:, None]
        metrics = {}
        for label, metric_index in (('upstream', 0), ('strict', 1)):
            # Report two category means separately and their MC-only average.
            block = {}
            for category, cols in (('backward', slice(0, 3)), ('realtime', slice(3, 9))):
                x, y = 100 * point[cols, metric_index].mean(), 100 * draws[:, cols, metric_index].mean(1)
                block[category] = {'delta_pp': float(x), 'ci95_pp': np.quantile(y, [.025, .975]).tolist()}
            y = 50 * (draws[:, :3, metric_index].mean(1) + draws[:, 3:, metric_index].mean(1))
            x = 50 * (point[:3, metric_index].mean() + point[3:, metric_index].mean())
            block['MC_two_category_average'] = {'delta_pp': float(x), 'ci95_pp': np.quantile(y, [.025, .975]).tolist()}
            metrics[label] = block
        contrasts[f'{a}/{ap}_minus_{b}/{bp}'] = metrics
    result = {'completed': True, 'inputs': inputs['id'], 'questions_per_model': len(questions),
              'sources': len(sources), 'exact_byte_clusters': len(clusters), 'scores': scores,
              'exploratory_paired_comparisons': contrasts, 'costs': costs,
              'prediction_receipt_sha256': receipts, 'official_overall': None,
              'bootstrap': {'draws': 10000, 'seed': 7, 'cluster': 'exact video bytes',
                            'aggregation': 'task-macro within categories; categories reported separately'},
              'scope': data['scope'], 'completed_unix': time.time()}
    write_json(root / 'report.json', result)
    return result
