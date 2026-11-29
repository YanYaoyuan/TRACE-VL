"""Complete-cohort shared/frozen score reduction; no partial-quality decisions."""
from pathlib import Path

import numpy as np

from trace_vl.complementary_memory.analysis import question_metrics
from trace_vl.core_vlm import dual_endpoint_eval, endpoint_reader_eval as ev
from trace_vl.core_vlm.data import sha256

POLICIES, DELAYS = tuple(ev.POLICIES), (0, 15, 60, 180, 300)
OLD = Path('/data/yyy/tracevl-runs/endpoint-reader-eval-b0a2fad-003')
FINAL = Path('/data/yyy/tracevl-runs/reader-scale1024-eval-89e1f30-001')


def _collect(folder, inputs, variant, *, dual=False):
    folder = Path(folder) / variant
    sources = inputs['reference']['sources']
    assert len(sources) == 77 and sum(len(s['queries']) for s in sources) == 385
    assert len(list((folder / 'sources').glob('*.json'))) == 77
    assert len(list((folder / 'questions').glob('*.json'))) == 385
    rows, audits, hashes = {}, [], {}
    for source in sources:
        path = folder / 'sources' / f"{ev.digest(source['source_group'])}.json"
        audit = ev.read(path)
        assert audit['completed'] and audit['inputs'] == inputs['id']
        assert audit['source_group'] == source['source_group']
        assert audit['questions'] == len(source['queries'])
        assert audit['steps'] == max(q['planned_encoder_calls'] for q in source['queries'])
        parity = audit['parity']
        assert parity['exact_packing'] and np.isfinite(parity['max_letter_logit_gap'])
        assert parity['max_letter_logit_gap'] <= parity.get('tolerance', .5)
        if dual:
            assert audit['prefix_mode'] == 'frozen_ingestion_adapted_query'
            assert parity['mode'] == 'staged_native_prefix_query'
        hashes[str(path)] = sha256(path)
        audits.append(audit)
        assert sorted(q['delay_seconds'] for q in source['queries']) == list(DELAYS)
        for q in source['queries']:
            path = folder / 'questions' / f"{ev.digest(q['id'])}.json"
            row = ev.read(path)
            assert row['completed'] and row['inputs'] == inputs['id'] and row['variant'] == variant
            assert row['id'] == q['id'] and row['id'] not in rows and row['gold'] == q['answer']
            assert row['source_group'] == source['source_group'] and row['video_sha256'] == source['video_sha256']
            assert row['query_time'] == q['query_time'] and row['target_time'] == q['target_time']
            assert row['delay_seconds'] == q['delay_seconds'] and row['steps_seen'] == q['planned_encoder_calls']
            assert set(row['predictions']) == set(POLICIES)
            assert all(s['kv_steps'] == min(40, row['steps_seen']) for s in row['streams'].values())
            if dual:
                assert row['prefix_mode'] == 'frozen_ingestion_adapted_query'
            for prediction in row['predictions'].values():
                values = np.asarray(prediction['option_logits_fp32'], dtype=np.float64)
                assert values.shape == (len(q['options']),) and np.isfinite(values).all()
                assert prediction['choice'] == int(values.argmax())
            hashes[str(path)] = sha256(path)
            rows[q['id']] = row
    assert len(rows) == 385
    return rows, audits, hashes


def _analysis(reference, rows):
    result = {}
    for delay in DELAYS:
        ids = [q['id'] for s in reference['sources'] for q in s['queries'] if q['delay_seconds'] == delay]
        clusters = [rows['shared'][i]['video_sha256'] for i in ids]
        assert len(ids) == 77 and len(set(clusters)) == 73
        values = [{(arm, policy): question_metrics(rows[arm][i]['predictions'][policy]['option_logits_fp32'],
                                                   rows[arm][i]['gold'])
                   for arm in ('shared', 'frozen') for policy in POLICIES} for i in ids]
        arms = {f'{arm}/{policy}': {m: float(np.mean([v[arm, policy][m] for v in values]))
                                   for m in ('nll', 'acc')} for arm in ('shared', 'frozen') for policy in POLICIES}
        differences = {p: {m: ev.cluster_paired([v['frozen', p][m] - v['shared', p][m]
                                                for v in values], clusters) for m in ('nll', 'acc')}
                       for p in POLICIES}
        adjusted = {m: ev.cluster_paired([(v['frozen', 'reservoir17'][m] - v['frozen', 'text_only'][m])
                                         - (v['shared', 'reservoir17'][m] - v['shared', 'text_only'][m])
                                         for v in values], clusters) for m in ('nll', 'acc')}
        result[str(delay)] = {'sources': 77, 'exact_byte_clusters': 73, 'arms': arms,
                              'frozen_minus_shared': differences, 'text_adjusted_difference': adjusted}
    return result


def regression(old=OLD, final=FINAL):
    """CPU-only reducer regression on already published predictions; writes nothing."""
    old, final = Path(old), Path(final)
    a, b = ev.load_inputs(old), ev.load_inputs(final)
    assert a['reference'] == b['reference']
    expected = ev.read(final / 'report.json')
    assert expected['completed'] and expected['inputs'] == b['id'] and expected['baseline_inputs'] == a['id']
    assert sha256(final / 'report.json') == 'fb374c2e730cdd85fdc983762d32cc07fe43a5bbe94112ea6d323df1017b636c'
    shared = _collect(old, a, 'trained_reservoir')[0]
    frozen = _collect(final, b, 'trained_reservoir')[0]
    actual = _analysis(a['reference'], {'shared': shared, 'frozen': frozen})
    checks, max_error = 0, 0.

    def compare(x, y):
        nonlocal checks, max_error
        error = float(np.max(np.abs(np.asarray(x) - np.asarray(y))))
        assert error < 1e-10
        checks += 1
        max_error = max(max_error, error)

    for delay, got in actual.items():
        want = expected['analysis'][delay]
        for arm, prior in (('shared', 'pilot_reservoir'), ('frozen', 'scaled_reservoir')):
            for policy in POLICIES:
                for metric in ('nll', 'acc'):
                    compare(got['arms'][f'{arm}/{policy}'][metric], want['arms'][f'{prior}/{policy}'][metric])
        for name, values in {**got['frozen_minus_shared'], 'adjusted': got['text_adjusted_difference']}.items():
            target = want['text_adjusted_difference'] if name == 'adjusted' else want['scaled_minus_pilot'][name]
            for metric in ('nll', 'acc'):
                assert values[metric]['sources'] == target[metric]['sources'] == 77
                assert values[metric]['byte_clusters'] == target[metric]['byte_clusters'] == 73
                for field in ('mean', 'ci95', 'ci97_5'):
                    compare(values[metric][field], target[metric][field])
    return {'completed': True, 'numeric_checks': checks, 'max_numeric_difference': max_error,
            'source': 'Published final-versus-pilot predictions, relabelled only inside this numerical regression.',
            'reference_report_sha256': sha256(final / 'report.json'), 'model_calls': 0}


def report(root):
    root = Path(root)
    inputs = ev.load_inputs(root)
    assert inputs['dual_code'] == dual_endpoint_eval.code_identity()
    rows, audits, hashes = {}, [], {}
    for arm in ('shared', 'frozen'):
        rows[arm], checked, files = _collect(root, inputs, arm, dual=arm == 'frozen')
        audits.extend(checked)
        hashes.update(files)
    result = {'completed': True, 'inputs': inputs['id'], 'sources_per_arm': 77, 'queries_per_arm': 385,
              'policies': list(POLICIES), 'analysis': _analysis(inputs['reference'], rows),
              'primary': '300s same-Reservoir option-normalized NLL, frozen minus matched shared; negative favors frozen',
              'primary_interval': '95% exact-byte-cluster bootstrap; accuracy, other delays/read controls and text adjustment exploratory',
              'memory_seed': 17, 'training_seed': 17, 'official_benchmark': False,
              'scope': 'Matched128-new-source mechanism pilot; reused development data, single seed. '
                       'Two-backbone frozen ingestion has extra model-memory cost; no unseen/official or novelty claim.',
              'perception_scope': '0s anchored-state recall is a proxy, not full current perception.',
              'peak_allocated_gib': max(a['peak_allocated_gib'] for a in audits),
              'max_native_parity_gap': max(a['parity']['max_letter_logit_gap'] for a in audits),
              'prediction_receipt_sha256': hashes}
    ev.write_json(root / 'report.json', result)
    return result
