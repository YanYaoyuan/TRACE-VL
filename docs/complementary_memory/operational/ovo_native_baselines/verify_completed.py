"""Independent A100 CPU audit from raw generated tokens; no project imports.

Recompute every reported metric/interval and describe post-hoc routing headroom.
Only a local tokenizer is executed; no language/vision model is loaded.
"""
import hashlib
import json
import math
import re
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

ROOT = Path('/data/yyy/tracevl-runs/ovo-native-baselines-20261130-001')
VARIANTS = ('original', 'plain', 'reservoir64')
POLICIES = ('reservoir40', 'recent8', 'native_recent2', 'text_only')
BACKWARD = ('EPM', 'ASI', 'HLD')
REALTIME = ('OCR', 'ACR', 'ATR', 'STU', 'FPD', 'OJR')
TASKS = BACKWARD + REALTIME
started = time.time()


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def git_blob(raw):
    return hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()


inputs, data, report = (read(ROOT / n) for n in ('inputs.json', 'data.json', 'report.json'))
for value in (inputs, data):
    assert value['id'] == identity({k: v for k, v in value.items() if k != 'id'})
assert inputs['id'] == report['inputs'] == 'ff96b870b056bd449e8a6aec724cf7ebd6849932ed892db4a2cc49be3d70089b'
assert inputs['data_id'] == data['id'] == '8161c4e62d5dfddd4b661198b971e0db06396e526b00a5e462db4c5ec5e47105'
assert inputs['data_sha256'] == sha(ROOT / 'data.json')
assert sha(ROOT / 'report.json') == '5853d39902de612408b1d48d2df09ed4cc2b62bb4881dc6c55cc714a7515030d'
assert report['completed'] and report['official_overall'] is None
assert read(ROOT / 'runtime-status.json')['stage'] == 'completed'
for phase in ('cpu', 'smoke', 'full'):
    jobs = read(ROOT / f'{phase}-jobs.json')
    assert jobs['status'] == 'completed' and all(w['exit_code'] == 0 for w in jobs['workers'].values())
for name, digest in inputs['code'].items():
    assert sha(ROOT / 'source/src/trace_vl' / name) == digest
for name, digest in inputs['operational_code'].items():
    assert sha(ROOT / name) == digest
for name, digest in inputs['upstream_blobs'].items():
    assert git_blob((ROOT / 'upstream' / name).read_bytes()) == digest
model = Path(data['model'])
for name, digest in data['model_identity'].items():
    assert sha(model / name) == digest
for value in data['checkpoints'].values():
    checkpoint = Path(value['path'])
    assert read(checkpoint / 'complete.json') == value['receipt']
    for name, digest in value['receipt']['files'].items():
        assert sha(checkpoint / name) == digest
assert data['known_training_alias_overlap'] == data['exact_training_byte_overlap'] == 0
assert sha('/nas-data/vlm/yyy/tracevl-data/core-transfer-v1-f1c19a7/ovo.jsonl') == data['manifest_sha256']
assert sha('/nas-data/vlm/data/OVO_Bench/ovo_bench_new.json') == data['annotation_sha256']
sources = data['sources']
assert len(sources) == 260 and sum(len(s['queries']) for s in sources) == 674
questions = [q for s in sources for q in s['queries']]
assert len({q['id'] for q in questions}) == 674
assert set(q['task'] for q in questions) == set(TASKS)
assert all(q['split'] == 'val' for q in questions)
assert sum(s['steps'] for s in sources) == data['total_steps'] == 59293
assert set(sum(data['shards'], [])) == {s['source_key'] for s in sources}
assert len(sum(data['shards'], [])) == 260
receipts = report['prediction_receipt_sha256']
assert len(receipts) == 2802
for path, digest in receipts.items():
    assert Path(path).is_relative_to(ROOT / 'full') and sha(path) == digest
tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
configuration = read(model / 'config.json')
generation = read(model / 'generation_config.json') if (model / 'generation_config.json').exists() else {}
eos = generation.get('eos_token_id', configuration.get('eos_token_id', configuration.get('text_config', {}).get('eos_token_id')))
if type(eos) is int:
    eos = [eos]
assert eos and all(type(t) is int for t in eos)
lineages, rows, audits = {}, {}, {}
formatting, predictions = {}, {}
source_index = {}
for source in sources:
    assert sha(source['video']) == source['video_sha256']
    assert sha(source['metadata']) == source['metadata_sha256']
    assert len(source['times']) == source['steps'] and len(source['indices']) == 2 * source['steps']
    for q in source['queries']:
        source_index[q['id']] = source
for variant in VARIANTS:
    directory = ROOT / 'full' / variant
    assert len(list((directory / 'sources').glob('*.json'))) == 260
    assert len(list((directory / 'questions').glob('*.json'))) == 674
    rows[variant], audits[variant] = {}, []
    for source in sources:
        path = directory / 'sources' / f"{source['source_key']}.json"
        assert str(path) in receipts
        audit = read(path)
        assert audit['completed'] and audit['inputs'] == inputs['id']
        assert audit['source_key'] == source['source_key'] and audit['video_sha256'] == source['video_sha256']
        assert audit['steps'] == source['steps'] and audit['questions'] == len(source['queries'])
        p = audit['parity']
        assert p['exact_packing'] and 0 <= p['max_full_vocabulary_logit_gap'] <= .5
        assert p['steps'] == min(8, source['steps'])
        if source['source_key'] in lineages:
            assert lineages[source['source_key']] == audit['decoded_lineage_sha256']
        lineages[source['source_key']] = audit['decoded_lineage_sha256']
        audits[variant].append(audit)
        for q in source['queries']:
            path = directory / 'questions' / f"{identity(q['id'])}.json"
            assert str(path) in receipts
            row = read(path)
            assert row['completed'] and row['inputs'] == inputs['id'] and row['variant'] == variant
            assert row['id'] == q['id'] and row['source_key'] == source['source_key']
            assert row['video_sha256'] == source['video_sha256'] and row['query_time'] == q['query_time']
            n = row['steps_seen']
            assert n == q['planned_encoder_calls'] and 0 < n <= source['steps']
            assert row['last_frame_time'] == source['times'][n - 1][-1] <= q['query_time']
            assert n == source['steps'] or source['times'][n][-1] > q['query_time']
            assert row['live_KV_values_unchanged'] and set(row['predictions']) == set(POLICIES)
            assert set(row['streams']) == {'reservoir40', 'recent8', 'native_recent2'}
            assert row['stream'] == row['streams']['reservoir40']
            for policy, maximum in (('reservoir40', 40), ('recent8', 8), ('native_recent2', 2)):
                stream = row['streams'][policy]
                assert stream['kv_steps'] <= maximum and stream['kv_steps'] == len(row['read_steps'][policy])
                assert all(0 <= i < n for i in row['read_steps'][policy])
                if policy != 'reservoir40':
                    assert row['read_steps'][policy] == list(range(max(0, n - maximum), n))
                else:
                    assert row['read_steps'][policy] == sorted(set(stream['history'] + stream['recent']))
                    assert stream['seen'] == n and len(stream['history']) <= 32 and len(stream['recent']) <= 8
            for value in row['predictions'].values():
                ids = value['token_ids']
                assert all(type(t) is int and t >= 0 for t in ids) and len(ids) <= 16
                assert value['response'] == tokenizer.decode(ids, skip_special_tokens=True)
                assert value['predicted_tokens'] == len(ids) + int(value['eos']) <= 16
                assert value['max_new_tokens'] == 16 and value['truncated'] == (not value['eos'])
                assert value['stop_reason'] == ('eos' if value['eos'] else 'max_new_tokens')
                assert value['stop_token_id'] in eos if value['eos'] else value['stop_token_id'] is None
                assert not any(t in eos for t in ids)
            rows[variant][q['id']] = row
    for policy in POLICIES:
        values, valid, ambiguous, truncated = [], 0, 0, 0
        for q in questions:
            value = rows[variant][q['id']]['predictions'][policy]
            text, gold = value['response'], chr(65 + q['answer'])
            values.append((int(gold in text), int(text.strip() == gold)))
            valid += re.fullmatch(r'\s*[A-' + chr(64 + len(q['options'])) + r']\s*', text) is not None
            ambiguous += len(set(re.findall(r'(?<![A-Za-z])([A-' + chr(64 + len(q['options'])) + r'])(?![A-Za-z])', text))) > 1
            truncated += value['truncated']
        predictions[variant, policy] = np.asarray(values)
        formatting[f'{variant}/{policy}'] = {'single_letter': valid, 'non_single_letter': 674 - valid,
            'ambiguous_standalone_letters': ambiguous, 'truncated': truncated,
            'upstream_correct': int(np.asarray(values)[:, 0].sum()), 'strict_correct': int(np.asarray(values)[:, 1].sum())}
        exported = read(ROOT / 'official-format' / f'{variant}-{policy}.private.json')
        all_exported = exported['backward'] + exported['realtime']
        assert not exported['forward'] and len(all_exported) == 674
        by_id = {r['id']: r for r in all_exported}
        assert len(by_id) == 674
        for q in questions:
            e = by_id[q['id']]
            assert all(e[k] == q[k] for k in ('question', 'video', 'task'))
            assert e['response'] == rows[variant][q['id']]['predictions'][policy]['response']
            assert e['ground_truth'] == chr(65 + q['answer'])
for q in questions:
    reference = rows['original'][q['id']]
    for variant in ('plain', 'reservoir64'):
        row = rows[variant][q['id']]
        for field in ('question_prompt_sha256', 'read_steps', 'streams'):
            assert row[field] == reference[field]

checks, max_error = 0, 0.


def compare(actual, expected):
    global checks, max_error
    difference = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    assert difference < 1e-10, (actual, expected)
    max_error = max(max_error, difference)
    checks += 1


task_members = [[i for i, q in enumerate(questions) if q['task'] == task] for task in TASKS]
for variant in VARIANTS:
    for policy in POLICIES:
        matrix = predictions[variant, policy]
        expected = report['scores'][variant][policy]
        for task, members in zip(TASKS, task_members, strict=True):
            assert expected['per_task'][task]['n'] == len(members)
            for col, metric in enumerate(('upstream_percent', 'strict_percent')):
                compare(100 * matrix[members, col].mean(), expected['per_task'][task][metric])
        for category, selected in (('backward', task_members[:3]), ('realtime', task_members[3:])):
            for col, metric in enumerate(('upstream_percent', 'strict_percent')):
                compare(100 * np.mean([matrix[m, col].mean() for m in selected]), expected['category_macros'][category][metric])
    for name, actual in (('source_seconds', sum(a['seconds'] for a in audits[variant])),
                         ('steps', sum(a['steps'] for a in audits[variant])),
                         ('peak_allocated_gib', max(a['peak_allocated_gib'] for a in audits[variant]))):
        compare(actual, report['costs'][variant][name])

# An independent implementation resamples cluster multiplicities then uses
# matrix products, instead of the producer's indexed per-cluster tensors.
cluster_ids = list(dict.fromkeys(source_index[q['id']]['video_sha256'] for q in questions))
assert len(cluster_ids) == 260
members = [[i for i, q in enumerate(questions) if source_index[q['id']]['video_sha256'] == key] for key in cluster_ids]
counts = np.asarray([[sum(questions[i]['task'] == t for i in group) for t in TASKS] for group in members])
sample = np.random.default_rng(7).integers(0, 260, size=(10000, 260))
weights = np.zeros((10000, 260), np.int64)
for i, indices in enumerate(sample):
    weights[i] = np.bincount(indices, minlength=260)
denominator = weights @ counts
assert (denominator > 0).all()


def paired(difference):
    sums = np.asarray([[difference[[i for i in group if questions[i]['task'] == t]].sum(0) for t in TASKS]
                       for group in members])
    draws = (weights @ sums.reshape(260, -1)).reshape(10000, 9, -1) / denominator[:, :, None]
    point = sums.sum(0) / counts.sum(0)[:, None]
    result = {}
    for col, metric in enumerate(('upstream', 'strict')):
        result[metric] = {}
        for category, selected in (('backward', slice(0, 3)), ('realtime', slice(3, 9))):
            p, b = 100 * point[selected, col].mean(), 100 * draws[:, selected, col].mean(1)
            result[metric][category] = {'delta_pp': float(p), 'ci95_pp': np.quantile(b, [.025, .975]).tolist()}
        p = 50 * (point[:3, col].mean() + point[3:, col].mean())
        b = 50 * (draws[:, :3, col].mean(1) + draws[:, 3:, col].mean(1))
        result[metric]['MC_two_category_average'] = {'delta_pp': float(p), 'ci95_pp': np.quantile(b, [.025, .975]).tolist()}
    return result


pairs = [('reservoir64', 'reservoir40', 'plain', 'reservoir40'), ('plain', 'reservoir40', 'original', 'reservoir40')]
pairs += [(v, 'reservoir40', v, 'native_recent2') for v in VARIANTS]
for a, ap, b, bp in pairs:
    actual = paired(predictions[a, ap] - predictions[b, bp])
    expected = report['exploratory_paired_comparisons'][f'{a}/{ap}_minus_{b}/{bp}']
    for metric in actual:
        for category, value in actual[metric].items():
            compare(value['delta_pp'], expected[metric][category]['delta_pp'])
            compare(value['ci95_pp'], expected[metric][category]['ci95_pp'])
assert checks == 333

posthoc = {}
for variant in VARIANTS:
    reservoir = predictions[variant, 'reservoir40']
    posthoc[variant] = {'paired_controls': {}, 'oracle_routing': {}}
    for control in ('recent8', 'native_recent2', 'text_only'):
        other = predictions[variant, control]
        block = {'paired': paired(reservoir - other), 'correctness_overlap': {}}
        for category, indices in (('backward', sum(task_members[:3], [])), ('realtime', sum(task_members[3:], []))):
            block['correctness_overlap'][category] = {}
            for col, name in enumerate(('upstream', 'strict')):
                left, right = reservoir[indices, col], other[indices, col]
                block['correctness_overlap'][category][name] = {
                    'questions': len(indices), 'reservoir_only_correct': int(((left == 1) & (right == 0)).sum()),
                    'control_only_correct': int(((left == 0) & (right == 1)).sum()),
                    'both_correct': int(((left == 1) & (right == 1)).sum()), 'both_wrong': int(((left == 0) & (right == 0)).sum())}
        posthoc[variant]['paired_controls'][control] = block
        if control == 'native_recent2':
            # Answer-aware selection is ONLY an upper bound on this reused dev
            # set. It must not be trained/reported as a deployable method.
            posthoc[variant]['oracle_routing'] = paired(np.maximum(reservoir, other) - other)
    posthoc[variant]['dense2_minus_pooled8'] = paired(predictions[variant, 'native_recent2'] - predictions[variant, 'recent8'])

output = {'verified': True, 'checked_unix': time.time(), 'seconds': time.time() - started,
          'model_forwards': 0, 'project_scorer_imports': False, 'tokenizer_only': True,
          'inputs': inputs['id'], 'data_id': data['id'], 'report_sha256': sha(ROOT / 'report.json'),
          'source_receipts': 780, 'question_records': 2022, 'generated_responses': 8088,
          'receipt_hashes': 2802, 'exact_byte_clusters': 260, 'numeric_checks': checks,
          'maximum_numeric_difference': max_error, 'EOS_ids': eos, 'formatting': formatting,
          'posthoc': posthoc, 'scope': data['scope'], 'official_overall': None,
          'posthoc_note': 'Exploratory saved-prediction controls and gold-oracle routing headroom; '
                          'not new model accuracy, deployable retrieval or proof of a writer method.'}
with (ROOT / 'independent-completion-verification.json').open('x') as handle:
    handle.write(json.dumps(output, indent=2) + '\n')
print('OVO_INDEPENDENT_VERIFIED=' + json.dumps({k: v for k, v in output.items() if k not in ('posthoc', 'formatting')}))
