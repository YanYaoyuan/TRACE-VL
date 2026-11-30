"""Independent raw-token CPU verification; no project scorer/model imports."""
import ast
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

ROOT = Path('/data/yyy/tracevl-runs/ovo-spatial-control-20261130-001')
TASKS = ('EPM', 'ASI', 'HLD', 'OCR', 'ACR', 'ATR', 'STU', 'FPD', 'OJR')
started = time.time()


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


inputs, report = read(ROOT / 'inputs.json'), read(ROOT / 'report.json')
assert inputs['id'] == identity({k: v for k, v in inputs.items() if k != 'id'})
assert inputs['id'] == report['inputs'] == 'aab05e0fbbf42b66deddf0f45e80b8762c0ed72a951aa5b1b5a09991a6cc632b'
assert sha(ROOT / 'report.json') == '38301b1777693a7404f730e74567d8e20324a27e2088e273b74fd0a731617b26'
assert report['completed'] and read(ROOT / 'status.json')['stage'] == 'completed'
for phase in ('cpu', 'smoke', 'full'):
    jobs = read(ROOT / f'{phase}-jobs.json')
    assert jobs['status'] == 'completed' and all(w['exit_code'] == 0 for w in jobs['workers'].values())
for name, checksum in inputs['code'].items():
    assert sha(ROOT / name) == checksum
base = Path(inputs['reference_root'])
reference, data, old_report = (read(base / n) for n in ('inputs.json', 'data.json', 'report.json'))
assert sha(base / 'report.json') == inputs['reference_report_sha256']
assert sha(base / 'data.json') == inputs['reference_data_sha256']
assert reference['id'] == inputs['reference_inputs'] and data['id'] == inputs['reference_data_id']
for name, checksum in reference['code'].items():
    assert sha(base / 'source/src/trace_vl' / name) == checksum
assert inputs['model_identity'] == data['model_identity']
model = Path(inputs['model'])
for name, checksum in inputs['model_identity'].items():
    assert sha(model / name) == checksum
tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
tree = ast.parse((base / 'upstream/constant.py').read_text())
template = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == 'BR_PROMPT_TEMPLATE' for t in n.targets)][0]
sources = {s['source_key']: s for s in data['sources']}
questions = {q['id']: (s, q) for s in data['sources'] for q in s['queries']}
selected = inputs['selected']
assert len(selected) == len(questions) == len({q['id'] for q in selected}) == 674
assert {q['id'] for q in selected} == questions.keys()
assert len(set(s['source_key'] for s in selected)) == 260
assigned = sum(inputs['shards'], [])
assert len(assigned) == len(set(assigned)) == 674 and set(assigned) == questions.keys()
assert len(list((ROOT / 'full/questions').glob('*.json'))) == 674
assert len(report['receipt_sha256']) == 674
source_decode, rows = {}, []
visual_tokens, kv_tokens = {'dense2': [], 'pool2': []}, {'dense2': [], 'pool2': []}
for source in sources.values():
    assert sha(source['video']) == source['video_sha256']
    assert sha(source['metadata']) == source['metadata_sha256']
for selected_row in selected:
    key = selected_row['id']
    source, q = questions[key]
    path = ROOT / 'full/questions' / f'{identity(key)}.json'
    assert sha(path) == report['receipt_sha256'][str(path)]
    row = read(path)
    assert row['completed'] and row['inputs'] == inputs['id'] and row['id'] == key
    assert row['source_key'] == source['source_key'] and row['video_sha256'] == source['video_sha256']
    n = q['planned_encoder_calls']
    assert row['frame_indices'] == source['indices'][2*max(0, n-2):2*n]
    assert row['times'] == source['times'][max(0, n-2):n]
    assert row['query_time'] == q['query_time'] and all(t <= q['query_time'] for pair in row['times'] for t in pair)
    assert row['dense_reproduced'] and row['next_position_equal']
    assert row['streams']['dense2']['next_position'] == row['streams']['pool2']['next_position']
    assert all(row['streams'][p]['kv_steps'] == len(row['times']) for p in ('dense2', 'pool2'))
    assert row['visual_tokens']['pool2'] == 16 * len(row['times']) <= row['visual_tokens']['dense2']
    expected_prompt = template.format(q['question'], '; '.join(f'{chr(65+i)}. {s}' for i, s in enumerate(q['options'])) + ';')
    assert row['question_prompt_sha256'] == hashlib.sha256(expected_prompt.encode()).hexdigest()
    old_path = base / 'full/original/questions' / path.name
    assert sha(old_path) == old_report['prediction_receipt_sha256'][str(old_path)]
    old = read(old_path)
    assert row['predictions']['dense2'] == old['predictions']['native_recent2']
    for policy, value in row['predictions'].items():
        assert policy in ('dense2', 'pool2') and value['response'] == tokenizer.decode(value['token_ids'], skip_special_tokens=True)
        assert value['predicted_tokens'] == len(value['token_ids']) + int(value['eos']) <= 16
        assert value['truncated'] == (not value['eos']) and value['max_new_tokens'] == 16
        assert value['stop_token_id'] == 248044 if value['eos'] else value['stop_token_id'] is None
        visual_tokens[policy].append(row['visual_tokens'][policy])
        kv_tokens[policy].append(row['streams'][policy]['kv_tokens'])
    smoke = ROOT / 'smoke/questions' / path.name
    if smoke.exists():
        early = read(smoke)
        assert early['predictions'] == row['predictions'] and early['decoded_rgb_sha256'] == row['decoded_rgb_sha256']
    source_decode.setdefault(source['source_key'], row['source_decode_seconds'])
    assert source_decode[source['source_key']] == row['source_decode_seconds']
    rows.append(row)

checks, error_max = 0, 0.


def compare(actual, expected):
    global checks, error_max
    error = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    assert error < 1e-10, (actual, expected)
    checks += 1
    error_max = max(error_max, error)


queries = [questions[row['id']][1] for row in rows]
members = [[i for i, q in enumerate(queries) if q['task'] == task] for task in TASKS]
values = {}
for policy in ('dense2', 'pool2'):
    values[policy] = np.asarray([[int(chr(65+q['answer']) in row['predictions'][policy]['response']),
                                 int(chr(65+q['answer']) == row['predictions'][policy]['response'].strip())]
                                for q, row in zip(queries, rows, strict=True)])
    for task, idx in zip(TASKS, members, strict=True):
        wanted = report['scores'][policy]['per_task'][task]
        assert wanted['n'] == len(idx)
        for col, metric in enumerate(('upstream_percent', 'strict_percent')):
            compare(100 * values[policy][idx, col].mean(), wanted[metric])
    for category, sets in (('backward', members[:3]), ('realtime', members[3:])):
        for col, metric in enumerate(('upstream_percent', 'strict_percent')):
            compare(100 * np.mean([values[policy][i, col].mean() for i in sets]),
                    report['scores'][policy]['category_macros'][category][metric])
clusters = {}
for i, row in enumerate(rows):
    clusters.setdefault(row['video_sha256'], []).append(i)
groups = list(clusters.values())
assert len(groups) == 260
counts = np.asarray([[sum(queries[i]['task'] == task for i in group) for task in TASKS] for group in groups])
sample = np.random.default_rng(7).integers(0, 260, size=(10000, 260))
weights = np.zeros((10000, 260), np.int64)
for i, draw in enumerate(sample):
    weights[i] = np.bincount(draw, minlength=260)
denominator = weights @ counts
assert (denominator > 0).all()
difference = values['pool2'] - values['dense2']
sums = np.asarray([[difference[[i for i in group if queries[i]['task'] == task]].sum(0) for task in TASKS] for group in groups])
draws = (weights @ sums.reshape(260, -1)).reshape(10000, 9, 2) / denominator[:, :, None]
point = sums.sum(0) / counts.sum(0)[:, None]
for col, metric in enumerate(('upstream', 'strict')):
    expected = report['pool2_minus_dense2'][metric]
    for category, selected_slice in (('backward', slice(0, 3)), ('realtime', slice(3, 9))):
        compare(100 * point[selected_slice, col].mean(), expected[category]['delta_pp'])
        compare(np.quantile(100 * draws[:, selected_slice, col].mean(1), [.025, .975]), expected[category]['ci95_pp'])
    compare(50*(point[:3, col].mean()+point[3:, col].mean()), expected['MC_two_category_average']['delta_pp'])
    compare(np.quantile(50*(draws[:, :3, col].mean(1)+draws[:, 3:, col].mean(1)), [.025, .975]),
            expected['MC_two_category_average']['ci95_pp'])
compare(sum(source_decode.values()), report['source_decode_seconds'])
compare(sum(row['seconds'] for row in rows), report['question_compute_seconds'])
compare(max(row['peak_allocated_gib'] for row in rows), report['peak_allocated_gib'])
assert checks == 59
out = {'verified': True, 'inputs': inputs['id'], 'report_sha256': sha(ROOT / 'report.json'),
       'checked_unix': time.time(), 'seconds': time.time()-started,
       'question_records': 674, 'generated_answers': 1348, 'exact_dense_reproduction': 674,
       'new_receipt_hashes': 674, 'reference_prediction_hashes': 674, 'numeric_checks': checks,
       'maximum_numeric_difference': error_max, 'model_forwards': 0, 'project_scorer_imports': False,
       'tokenizer_only': True, 'tokens': {p: {'mean_visual_tokens': float(np.mean(visual_tokens[p])),
                    'min_visual_tokens': min(visual_tokens[p]), 'max_visual_tokens': max(visual_tokens[p]),
                    'mean_KV_tokens': float(np.mean(kv_tokens[p]))} for p in ('dense2', 'pool2')},
       'scope': report['scope'], 'official_overall': None}
with (ROOT / 'independent-verification.json').open('x') as handle:
    handle.write(json.dumps(out, indent=2)+'\n')
print('SPATIAL_INDEPENDENT_VERIFIED='+json.dumps(out))
