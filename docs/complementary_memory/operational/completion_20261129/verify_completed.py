"""Independent CPU verification of all six evaluated checkpoint/role cells.

No project scorer/model imports or inference. Recompute from raw option logits,
and independently bind scored checkpoints to the real mixed training history.
"""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

ROLE = Path('/data/yyy/tracevl-runs/reader-role-intervention-3388f63-001')
PILOT = Path('/data/yyy/tracevl-runs/timed-supervision-pilot-20261129-002')
EVAL = PILOT / 'evaluation'
NATIVE = Path('/data/yyy/tracevl-runs/frozen-ingest-pair-eval-3388f63-001')
OLD_TRAIN = Path('/data/yyy/tracevl-runs/frozen-ingest-29cd6af-003/shared')
POLICIES = ('reservoir17', 'window40', 'recent_replay8', 'text_only')
DELAYS = (0, 15, 60, 180, 300)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(value, ensure_ascii=False):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=ensure_ascii).encode()).hexdigest()


def check_identity(value, ensure_ascii=False):
    assert value['id'] == identity({k: v for k, v in value.items() if k != 'id'}, ensure_ascii)


def tensor_digest(parameters):
    h = hashlib.sha256()
    for name, tensor in sorted(parameters.items()):
        v = tensor.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str((v.dtype, tuple(v.shape))).encode())
        h.update(v.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def checkpoint(path, expected):
    path = Path(path)
    assert read(path / 'complete.json') == expected
    for name, value in expected['files'].items():
        assert not Path(name).is_absolute() and '..' not in Path(name).parts
        assert sha(path / name) == value
    saved = torch.load(path / 'training.pt', map_location='cpu', weights_only=True)
    assert saved['run'] == expected['run'] and saved['update'] == expected['update']
    assert tensor_digest(saved['parameters']) == expected['adapter_sha256']
    adapter = {k.removeprefix('base_model.model.'): v
               for k, v in load_file(path / 'adapter/adapter_model.safetensors').items()}
    parameters = {k.replace('.default.', '.'): v for k, v in saved['parameters'].items()}
    assert adapter.keys() == parameters.keys()
    assert all(torch.equal(v, parameters[k]) and torch.isfinite(v).all() for k, v in adapter.items())
    return saved


def equal(a, b):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            equal(x, y)
    else:
        assert a == b


started = time.time()
ri, rr = read(ROLE / 'inputs.json'), read(ROLE / 'report.json')
pi, pr = read(EVAL / 'inputs.json'), read(EVAL / 'report.json')
ni = read(NATIVE / 'inputs.json')
config = read(PILOT / 'pilot-inputs.json')
for value in (ri, pi, ni, config):
    check_identity(value)
assert rr['completed'] and pr['completed']
assert rr['inputs'] == ri['id'] == 'a8c25cb9b120978ce428420d06540894ef2ff90b4ea91447dff79b0e93313a09'
assert pr['inputs'] == pi['id'] == '117cfdc76c42393a4d8679f4695ee88f1a12e5d404c4f43396aaf7424cea8bc3'
assert sha(EVAL / 'report.json') == 'ad595fbfb90ca8d09b71b6d54b345af502ec766fa6d93515e49baeef0813ec0b'
assert read(ROLE / 'status.json')['stage'] == read(PILOT / 'status.json')['stage'] == 'completed'
assert pi['training_config'] == config
assert pi['reference'] == ri['reference'] == ni['reference']
assert len(ri['reference']['sources']) == 77
assert sum(len(s['queries']) for s in ri['reference']['sources']) == 385
for root, filename in ((ROLE, 'evaluation-jobs.json'), (PILOT, 'evaluation-jobs.json')):
    jobs = read(root / filename)
    assert jobs['status'] == 'completed' and len(jobs['workers']) == 4
    assert all(w['exit_code'] == 0 for w in jobs['workers'].values())
assert read(PILOT / 'train-jobs.json')['status'] == 'completed'
for name, value in ri['operational_code'].items():
    assert sha(ROLE / name) == value
for name, value in config['operational_code'].items():
    assert sha(PILOT / name) == value
for name, value in config['source_code'].items():
    assert sha(PILOT / 'source' / name) == value
assert sha(ROLE / 'protocol.md') == ri['protocol_sha256']
assert sha(PILOT / 'protocol.md') == config['protocol_sha256']
module_paths = {
    'dual_endpoint_eval': 'core_vlm/dual_endpoint_eval.py', 'frozen_prefix_parity': 'core_vlm/frozen_prefix_parity.py',
    'endpoint_reader': 'core_vlm/endpoint_reader.py', 'reference_evaluator': 'core_vlm/endpoint_reader_eval.py',
    'evaluator': 'core_vlm/endpoint_reader_eval.py', 'native_state': 'complementary_memory/native_state.py',
    'state_stream': 'complementary_memory/state_stream.py', 'analysis': 'complementary_memory/analysis.py',
    'longstream': 'core_vlm/longstream.py', 'longstream_delayed': 'core_vlm/longstream_delayed.py',
    'native': 'core_vlm/native.py', 'qa': 'core_vlm/qa.py', 'backbone': 'v3/backbone.py', 'positions': 'v3/positions.py'}
for value, source in ((ri, ROLE / 'source'), (pi, PILOT / 'source')):
    for code in (value['code'], value.get('dual_code', {})):
        for name, digest in code.items():
            assert sha(source / 'src/trace_vl' / module_paths[name]) == digest
receipt_hashes = {}
for report in (rr, pr):
    for path, digest in report['prediction_receipt_sha256'].items():
        if path in receipt_hashes:
            assert receipt_hashes[path] == digest
        assert sha(path) == digest
        receipt_hashes[path] = digest
assert len(receipt_hashes) == 2772
for arm in ('old_old', 'new_new'):
    parity = read(ROLE / f'{arm}-parity.json')
    assert parity['passed'] and parity['inputs'] == ri['id']
    assert parity['max_saved_logit_gap'] == 0 and parity['stream_audits_exact']

# Actual candidate training history is authoritative. Inherited baseline fields
# in the evaluation manifest are not used as candidate training provenance.
run = read(PILOT / 'mixed/run.json')
old_run = read(OLD_TRAIN / 'run.json')
check_identity(run, True)
assert run['id'] == '45cf97a1cb3b99f1f52b22c2152805caff25ed95bc5e90ca439ad45be9ba46e1'
assert run['supervision_profile'] == 'timed_activity_aux' and run['weak_time_indexed_auxiliary']
assert not run['visual_grounding_verified'] and not run['prefix_gradients']
assert run['prefix_adapter']['mode'] == 'shared_trainable'
assert run['stage_sources'] == 128 and run['stage_updates'] == 32 and run['stage_QA'] == 816
assert run['batch_source_ids'] == config['batch_source_ids'] == old_run['batch_source_ids']
assert run['optimizer'] == old_run['optimizer'] and run['retention'] == old_run['retention']
assert run['initial_checkpoint'] == old_run['initial_checkpoint'] == ri['checkpoints']['old']['receipt']
assert run['initial_base_model'] == ri['reference']['model_identity']
for name, digest in run['code'].items():
    assert sha(PILOT / 'source/src/trace_vl/core_vlm' / name) == digest
data = Path(config['data_root'])
data_report = read(data / 'report.json')
assert sha(data / 'report.json') == run['data_receipt_sha256'] == config['data_receipt_sha256']
assert sha(data / 'native-plus-activity.private.jsonl') == run['manifest_sha256'] == config['mixed_sha256']
assert sha(data / 'native-control.private.jsonl') == config['native_sha256']
mixed_bytes, native_bytes = (data / 'native-plus-activity.private.jsonl').read_bytes(), (data / 'native-control.private.jsonl').read_bytes()
assert mixed_bytes.startswith(native_bytes)
source_rows = {}
for row in [json.loads(line) for line in mixed_bytes.splitlines()]:
    assert row['split'] == 'candidate_train_scale' and row['memory_necessity_verified'] is False
    source_rows.setdefault(row['source_id'], []).append(row)
stage_ids = [s for batch in config['batch_source_ids'] for s in batch]
assert len(stage_ids) == len(set(stage_ids)) == 128
assert sum(len(source_rows[s]) for s in stage_ids) == 816
assert sum(r.get('supervision_type') == 'timed_activity_caption_auxiliary'
           for s in stage_ids for r in source_rows[s]) == 181
assert sum(any(r.get('age_bin', '').startswith('history_') for r in source_rows[s]) for s in stage_ids) == 88
candidate = pi['checkpoints']['trained_reservoir']
assert candidate['path'] == str(PILOT / 'mixed/checkpoint-000032')
assert candidate['receipt']['run'] == run['id']
saved = checkpoint(candidate['path'], candidate['receipt'])
assert candidate['receipt']['adapter_sha256'] == '447158826359ff674bc88e3e7189845f870a7ac766e5090b28f13a6489ebda23'
assert len(saved['metrics']) == 32 and len(saved['rng']) == 4
assert all(int(s['step']) == 96 for s in saved['optimizer']['state'].values())
training_audits = []
for update, metric in enumerate(saved['metrics'], 1):
    assert metric['update'] == update and len(metric['sources']) == 4
    assert [r['rank'] for r in metric['sources']] == list(range(4))
    assert [r['source_id'] for r in metric['sources']] == run['batch_source_ids'][update - 1]
    for row in metric['sources']:
        assert row['questions'] == len(source_rows[row['source_id']])
        assert not row['prefix_gradients'] and not row['frozen_ingest'] and row['stream']['kv_steps'] == 40
        assert math.isfinite(row['mean_question_answer_ce']) and row['gradient_norm_before_clip'] > 0
        training_audits.append(row)
assert sum(r['questions'] for r in training_audits) == 816
baseline_state = checkpoint(ni['checkpoints']['shared']['path'], ni['checkpoints']['shared']['receipt'])
assert candidate['receipt']['adapter_sha256'] != ni['checkpoints']['shared']['receipt']['adapter_sha256']
for key in ('old', 'new'):
    c = ri['checkpoints'][key]
    checkpoint(c['path'], c['receipt'])
replay_run = read(PILOT / 'native-reproduction/run.json')
replay = checkpoint(PILOT / 'native-reproduction/checkpoint-000001', read(PILOT / 'native-reproduction/checkpoint-000001/complete.json'))
original = checkpoint(OLD_TRAIN / 'checkpoint-000001', read(OLD_TRAIN / 'checkpoint-000001/complete.json'))
for field in ('parameters', 'optimizer', 'rng'):
    equal(replay[field], original[field])

cells = {}
for arm, definition in ri['diagonal_runs'].items():
    folder = Path(definition['root'])
    assert sha(folder / 'report.json') == definition['report_sha256']
    cells[arm] = (folder, read(folder / 'inputs.json'), 'trained_reservoir', False)
for arm in ('old_ingest_new_query', 'new_ingest_old_query'):
    cells[arm] = (ROLE, ri, arm, True)
cells['native128'] = (NATIVE, ni, 'shared', False)
cells['mixed128'] = (EVAL, pi, 'trained_reservoir', False)
rows, source_receipts = {}, []
for cell, (root, manifest, variant, dual) in cells.items():
    check_identity(manifest)
    assert manifest['reference'] == ri['reference']
    assert len(list((root / variant / 'sources').glob('*.json'))) == 77
    assert len(list((root / variant / 'questions').glob('*.json'))) == 385
    rows[cell] = {}
    for source in manifest['reference']['sources']:
        path = root / variant / 'sources' / f"{identity(source['source_group'])}.json"
        assert str(path) in receipt_hashes
        audit = read(path)
        assert audit['completed'] and audit['inputs'] == manifest['id']
        assert audit['source_group'] == source['source_group'] and audit['questions'] == 5
        assert audit['steps'] == max(q['planned_encoder_calls'] for q in source['queries'])
        assert audit['parity']['exact_packing'] and audit['parity']['max_letter_logit_gap'] <= audit['parity'].get('tolerance', .5)
        if dual:
            assert audit['prefix_mode'] == 'frozen_ingestion_adapted_query'
        source_receipts.append(audit)
        for q in source['queries']:
            path = root / variant / 'questions' / f"{identity(q['id'])}.json"
            assert str(path) in receipt_hashes
            row = read(path)
            assert row['completed'] and row['inputs'] == manifest['id'] and row['variant'] == variant
            assert row['id'] == q['id'] and row['gold'] == q['answer']
            assert row['source_group'] == source['source_group'] and row['video_sha256'] == source['video_sha256']
            assert row['query_time'] == q['query_time'] and row['target_time'] == q['target_time']
            assert row['delay_seconds'] == q['delay_seconds'] and row['steps_seen'] == q['planned_encoder_calls']
            assert set(row['predictions']) == set(POLICIES)
            assert all(s['kv_steps'] == min(40, row['steps_seen']) for s in row['streams'].values())
            for prediction in row['predictions'].values():
                values = prediction['option_logits_fp32']
                assert len(values) == len(q['options']) and all(math.isfinite(v) for v in values)
                assert int(np.argmax(values)) == prediction['choice']
            assert q['id'] not in rows[cell]
            rows[cell][q['id']] = row
for cross, diagonal in (('old_ingest_new_query', 'new_new'), ('new_ingest_old_query', 'old_old')):
    assert all(rows[cross][q]['predictions']['text_only'] == rows[diagonal][q]['predictions']['text_only'] for q in rows[cross])

checks, maximum_error = 0, 0.
metrics, summaries, flips = {}, {}, {}


def compare(a, b):
    global checks, maximum_error
    error = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    assert error < 1e-10, (a, b)
    checks += 1
    maximum_error = max(maximum_error, error)


for delay in DELAYS:
    queries = [q for s in ri['reference']['sources'] for q in s['queries'] if q['delay_seconds'] == delay]
    clusters = {}
    for index, q in enumerate(queries):
        clusters.setdefault(rows['old_old'][q['id']]['video_sha256'], []).append(index)
    assert len(queries) == 77 and len(clusters) == 73
    members = list(clusters.values())
    sizes = np.asarray([len(m) for m in members])
    resamples = np.random.default_rng(7).integers(0, 73, size=(10000, 73))
    summaries[str(delay)] = {}
    for cell in cells:
        for policy in POLICIES:
            values = []
            for q in queries:
                logits = rows[cell][q['id']]['predictions'][policy]['option_logits_fp32']
                high = max(logits)
                loss = high + math.log(sum(math.exp(v - high) for v in logits)) - logits[q['answer']]
                values.append([loss, float(int(np.argmax(logits)) == q['answer'])])
            array = metrics[cell, policy] = np.asarray(values)
            report = rr if cell not in ('native128', 'mixed128') else pr
            wanted = report['analysis'][str(delay)]['arms'][f'{cell}/{policy}']
            for col, name in enumerate(('nll', 'acc')):
                compare(array[:, col].mean(), wanted[name])
            summaries[str(delay)][f'{cell}/{policy}'] = {'nll': float(array[:, 0].mean()),
                                                         'correct': int(array[:, 1].sum())}

    for name, a, b in (('old_ingestion_given_new_query', 'old_ingest_new_query', 'new_new'),
                        ('new_ingestion_given_old_query', 'new_ingest_old_query', 'old_old'),
                        ('mixed_minus_native', 'mixed128', 'native128')):
        differences = {p: metrics[a, p] - metrics[b, p] for p in POLICIES}
        differences['text_adjusted'] = differences['reservoir17'] - differences['text_only']
        flips.setdefault(name, {})[str(delay)] = {}
        for policy, difference in differences.items():
            sums = np.stack([difference[m].sum(0) for m in members])
            draws = sums[resamples].sum(1) / sizes[resamples].sum(1)[:, None]
            if name == 'mixed_minus_native':
                block = pr['analysis'][str(delay)]
                wanted = block['text_adjusted_difference'] if policy == 'text_adjusted' else block[name][policy]
            else:
                block = rr['analysis'][str(delay)]['contrasts'][name]
                wanted = block['text_adjusted_reservoir'] if policy == 'text_adjusted' else block[policy]
            for col, metric in enumerate(('nll', 'acc')):
                assert wanted[metric]['sources'] == 77 and wanted[metric]['byte_clusters'] == 73
                compare(difference[:, col].mean(), wanted[metric]['mean'])
                compare(np.quantile(draws[:, col], [.025, .975]), wanted[metric]['ci95'])
                compare(np.quantile(draws[:, col], [.0125, .9875]), wanted[metric]['ci97_5'])
            if policy != 'text_adjusted':
                av, bv = metrics[a, policy][:, 1], metrics[b, policy][:, 1]
                gains, losses = int(((av == 1) & (bv == 0)).sum()), int(((av == 0) & (bv == 1)).sum())
                n = gains + losses
                p = min(1., 2 * sum(math.comb(n, j) for j in range(min(gains, losses) + 1)) / 2**n) if n else 1.
                flips[name][str(delay)][policy] = {'candidate_correct': int(av.sum()), 'reference_correct': int(bv.sum()),
                                                    'gains': gains, 'losses': losses, 'exact_paired_p': p}
assert checks == 690
result = {'verified': True, 'checked_unix': time.time(), 'seconds': time.time() - started,
          'model_forwards': 0, 'project_scorer_imports': False,
          'source_receipts': len(source_receipts), 'question_records': sum(len(v) for v in rows.values()),
          'prediction_vectors': 6 * 385 * 4, 'receipt_hashes': len(receipt_hashes),
          'numeric_checks': checks, 'max_numeric_difference': maximum_error,
          'role_report_sha256': sha(ROLE / 'report.json'), 'supervision_report_sha256': sha(EVAL / 'report.json'),
          'role_inputs': ri['id'], 'supervision_inputs': pi['id'], 'actual_training_run': run['id'],
          'candidate_checkpoint': candidate['receipt'], 'native_update_parameters_Adam_RNG_exact': True,
          'training': {'new_sources': 128, 'native_QA': 635, 'auxiliary_QA': 181, 'mixed_QA': 816,
                       'historically_supervised_sources': 88, 'updates': 32, 'final_Adam_step': 96,
                       'peak_allocated_gib': max(r['peak_allocated_gib'] for r in training_audits),
                       'co_running_timings_not_standalone': True},
          'metadata_note': 'Candidate provenance bound to actual mixed/run.json, training_config and checkpoint. '
                           'Inherited baseline training fields in evaluation inputs are not current training history.',
          'all_endpoints': summaries, 'paired_flips': flips,
          'official_benchmark': False, 'scope': 'Reused anchored-state development cohort; one seed; no equivalence or broad novelty claim.'}
output = PILOT / 'completion-independent-verification.json'
with output.open('x') as handle:
    handle.write(json.dumps(result, indent=2) + '\n')
print('INDEPENDENT_COMPLETION_VERIFIED=' + json.dumps({k: v for k, v in result.items() if k not in ('all_endpoints', 'paired_flips')}))
