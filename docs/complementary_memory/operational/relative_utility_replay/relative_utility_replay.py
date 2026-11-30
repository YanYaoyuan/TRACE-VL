"""Single frozen paired-difference replay; adaptive development, not confirmation.

Run on A100 CPU only. No model forwards, pixel decoding or project imports.
Fit uses native TRAIN features/CE only. New weights are sealed before OVO
features or label-bearing data are opened; no variants or parameter search.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

NAMES = [*[f'prompt_projection_{i}' for i in range(32)],
         'full_vocab_entropy', 'top1_logprob', 'top1_top2_logprob_gap']
TASKS = ('EPM', 'ASI', 'HLD', 'OCR', 'ACR', 'ATR', 'STU', 'FPD', 'OJR')
ARMS = ('recent', 'history', 'relative_gate', 'entropy')
THRESHOLD, RIDGE, CLIP = .05, 1., 5.
SCOPE = ('ADAPTIVE_DEVELOPMENT_ABLATION: one fixed paired-difference variant motivated by the observed '
         'failed frozen transfer. Native TRAIN-only fit; existing branch features/generations replayed. '
         'No independent confirmatory, full benchmark, verified grounding, or novel method-gain claim.')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    def invalid(value):
        raise ValueError(f'nonfinite JSON constant {value}')
    return json.loads(Path(path).read_text(), parse_constant=invalid)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as handle:
        handle.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def identity(value):
    require(value['id'] == digest({k: v for k, v in value.items() if k != 'id'}), 'JSON identity changed')


def _branch(record):
    require(isinstance(record, dict), 'branch feature record required')
    require(record.get('feature_names') == NAMES, 'feature names/order mismatch')
    require(type(record.get('projection_dim')) is int and record['projection_dim'] == 32
            and type(record.get('projection_seed')) is int and record['projection_seed'] == 17,
            'feature projection mismatch')
    values = record.get('features')
    require(isinstance(values, (list, tuple)) and len(values) == 35
            and all(type(v) in (int, float) and math.isfinite(v) for v in values),
            '35 finite branch features required')
    return np.asarray(values, dtype=np.float64)


def feature_difference(recent, history):
    """Gold-free inference API; raw history-minus-recent before normalization."""
    return _branch(history) - _branch(recent)


def _matrix(value, name):
    array = np.asarray(value, dtype=np.float64)
    require(array.ndim == 2 and array.shape[1] == 35 and array.shape[0] > 0
            and np.isfinite(array).all(), f'{name}: nonempty finite [N,35] array required')
    return array


def fit_relative(training):
    """Equal-source ridge with TRAIN RMS, zero intercept, equivalent +/- pairs."""
    require(isinstance(training, list) and training, 'nonempty training sources required')
    differences, targets, weights = [], [], []
    for source in training:
        difference = _matrix(source['difference'], 'training differences')
        target = np.asarray(source['utility'], dtype=np.float64)
        require(target.shape == (len(difference),) and np.isfinite(target).all(),
                'one finite training utility per difference required')
        differences.append(difference)
        targets.append(np.clip(target, -CLIP, CLIP))
        weights.append(np.full(len(difference), 1. / (len(training) * len(difference))))
    x, y, w = np.concatenate(differences), np.concatenate(targets), np.concatenate(weights)
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        scales = np.sqrt(np.sum(w[:, None] * x**2, axis=0))
        scales[scales == 0] = 1.
        z = x / scales
        matrix = z.T @ (w[:, None] * z) + RIDGE * np.eye(35)
        coefficients = np.linalg.solve(matrix, z.T @ (w * y))
    require(np.isfinite(scales).all() and (scales > 0).all() and np.isfinite(coefficients).all(),
            'nonfinite relative gate parameters')
    return {'scales': scales.tolist(), 'coefficients': coefficients.tolist(),
            'intercept': 0., 'threshold': THRESHOLD, 'ridge_lambda': RIDGE}


def fit_training_partition(sources):
    """Do not inspect heldout feature/label fields while fitting."""
    return fit_relative([source for source in sources if source['split'] == 'train'])


def predict_relative(parameters, difference):
    x = _matrix(difference, 'inference differences')
    scales = np.asarray(parameters['scales'], dtype=np.float64)
    coefficients = np.asarray(parameters['coefficients'], dtype=np.float64)
    require(scales.shape == coefficients.shape == (35,) and np.isfinite(scales).all()
            and (scales > 0).all() and np.isfinite(coefficients).all(), 'invalid saved gate vectors')
    require(parameters['intercept'] == 0. and parameters['threshold'] == THRESHOLD
            and parameters['ridge_lambda'] == RIDGE, 'fixed zero-intercept contract changed')
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        prediction = (x / scales) @ coefficients
    require(np.isfinite(prediction).all(), 'nonfinite relative utility')
    return prediction


def load_native(root):
    inputs, report, proof = [read(root / n) for n in
                             ('inputs.json', 'report.json', 'independent-verification.json')]
    identity(inputs)
    require(read(root / 'status.json')['stage'] == 'completed' and report['completed'] is True,
            'native parent incomplete')
    require(proof['verified'] is True and proof['inputs'] == report['inputs'] == inputs['id']
            and proof['report_sha256'] == sha(root / 'report.json'), 'native independent proof mismatch')
    wanted = {source['source_id']: source for source in inputs['sources']}
    require(len(wanted) == len(inputs['sources']) == 160, '160 native sources required')
    require(len({s['source_group_id'] for s in wanted.values()}) == 160
            and len({s['video_sha256'] for s in wanted.values()}) == 160, 'native split source/byte overlap')
    require(sum(s['split'] == 'train' for s in wanted.values()) == 128
            and sum(s['split'] == 'validation' for s in wanted.values()) == 32, '128/32 split required')
    receipts = report['feature_receipts']
    require(len(receipts) == len(list((root / 'features').glob('*.json'))) == 160,
            'native feature coverage incomplete')
    sources, seen, qa_seen = [], set(), set()
    for relative, checksum in sorted(receipts.items()):
        path = (root / relative).resolve()
        require(path.is_relative_to((root / 'features').resolve()) and sha(path) == checksum,
                'native source receipt mismatch')
        row = read(path)
        key = row['source_id']
        require(key in wanted and key not in seen and row['complete'] is True
                and row['inputs'] == inputs['id'], 'native source identity/completion')
        source = wanted[key]
        require(all(row[name] == source[name] for name in ('split', 'source_group_id', 'video_sha256')),
                'native source/split metadata changed')
        expected_ids = set(source['question_ids'])
        qs = sorted(row['questions'], key=lambda q: q['id'])
        require(len(qs) == len(expected_ids) and {q['id'] for q in qs} == expected_ids
                and not expected_ids & qa_seen, 'native QA coverage changed')
        d, recent_ce, history_ce, entropy = [], [], [], []
        for q in qs:
            d.append(feature_difference(q['recent'], q['history']))
            losses = [q[b]['answer_mean_ce'] for b in ('recent', 'history')]
            require(all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in losses),
                    'invalid native answer CE')
            recent_ce.append(losses[0])
            history_ce.append(losses[1])
            entropy.append(q['history']['features'][32] < q['recent']['features'][32])
        recent_ce, history_ce = np.asarray(recent_ce), np.asarray(history_ce)
        sources.append({'source_id': key, 'source_group_id': row['source_group_id'],
                        'video_sha256': row['video_sha256'], 'split': row['split'],
                        'question_ids': [q['id'] for q in qs], 'difference': np.asarray(d),
                        'utility': recent_ce-history_ce, 'recent_ce': recent_ce,
                        'history_ce': history_ce, 'entropy_history': np.asarray(entropy)})
        seen.add(key)
        qa_seen.update(expected_ids)
    require(seen == set(wanted) and len(qa_seen) == 800
            and sum(len(s['question_ids']) for s in sources if s['split'] == 'train') == 640
            and sum(len(s['question_ids']) for s in sources if s['split'] == 'validation') == 160,
            'native full population changed')
    lineage = {'inputs': inputs['id'], 'inputs_sha256': sha(root / 'inputs.json'),
               'report_sha256': sha(root / 'report.json'),
               'independent_proof_sha256': sha(root / 'independent-verification.json'),
               'feature_receipts': receipts, 'source_records': 160, 'question_records': 800}
    return sorted(sources, key=lambda s: s['source_id']), lineage


def native_result(sources, parameters, *, intervals):
    order = ('recent', 'history', 'relative_gate', 'entropy', 'answer_aware_CE_oracle')
    values, decisions = [], []
    for source in sources:
        prediction = predict_relative(parameters, source['difference'])
        choice = prediction > THRESHOLD
        r, h = source['recent_ce'], source['history_ce']
        arrays = [r, h, np.where(choice, h, r),
                  np.where(source['entropy_history'], h, r), np.minimum(r, h)]
        values.append([float(a.mean()) for a in arrays])
        decisions.append(float(choice.mean()))
    values = np.asarray(values)
    result = {'sources': len(sources), 'questions': sum(len(s['question_ids']) for s in sources),
              'source_mean_answer_token_CE': dict(zip(order, values.mean(0).tolist(), strict=True)),
              'source_mean_history_fraction': float(np.mean(decisions))}
    if intervals:
        # Each native selected source has a unique byte cluster, explicitly checked.
        cluster_order = sorted(range(len(sources)), key=lambda i: sources[i]['video_sha256'])
        values = values[cluster_order]
        sample = np.random.default_rng(7).integers(0, len(sources), (10000, len(sources)))
        draws = values[sample].mean(1)
        result['relative_gate_minus'] = {}
        for comparator in ('recent', 'history', 'entropy'):
            index = order.index(comparator)
            result['relative_gate_minus'][comparator] = {
                'mean': float((values[:, 2]-values[:, index]).mean()),
                'CI95': np.quantile(draws[:, 2]-draws[:, index], [.025, .975]).tolist()}
        result['bootstrap'] = {'clusters': len(sources), 'draws': 10000, 'seed': 7,
                               'unit': 'exact video bytes; equal-source means'}
    return result


def ovo_scores(questions, responses):
    scores, arrays, invalid = {}, {}, {}
    for arm in ARMS:
        texts = responses[arm]
        require(len(texts) == len(questions), 'response coverage mismatch')
        values = []
        invalid[arm] = 0
        for q, text in zip(questions, texts, strict=True):
            require(isinstance(text, str) and type(q['answer']) is int
                    and 0 <= q['answer'] < len(q['options']), 'invalid MC response or target')
            gold = chr(65+q['answer'])
            values.append([int(gold in text), int(text.strip() == gold)])
            parsed = text.strip()
            invalid[arm] += int(len(parsed) != 1 or not 'A' <= parsed < chr(65+len(q['options'])))
        array = np.asarray(values, dtype=np.int64)
        arrays[arm] = array
        per_task = {}
        for task in TASKS:
            selected = np.asarray([q['task'] == task for q in questions])
            require(selected.any(), 'required MC task missing')
            per_task[task] = {'n': int(selected.sum()),
                'upstream_percent': float(100*array[selected, 0].mean()),
                'strict_percent': float(100*array[selected, 1].mean())}
        categories = {}
        for category, tasks in (('backward', TASKS[:3]), ('realtime', TASKS[3:])):
            categories[category] = {metric: float(np.mean([per_task[t][metric] for t in tasks]))
                                   for metric in ('upstream_percent', 'strict_percent')}
        scores[arm] = {'questions': len(questions), 'per_task': per_task, 'category_macros': categories,
                      'official_overall': None}
    return scores, arrays, invalid


def ovo_contrasts(questions, arrays, byte_ids):
    clusters = {}
    for i, checksum in enumerate(byte_ids):
        clusters.setdefault(checksum, []).append(i)
    groups = list(clusters.values())
    require(len(groups) == 260, '260 exact byte clusters required')
    counts = np.asarray([[sum(questions[i]['task'] == task for i in group)
                          for task in TASKS] for group in groups])
    sample = np.random.default_rng(7).integers(0, len(groups), (10000, len(groups)))
    denominator = counts[sample].sum(1)
    require((denominator > 0).all(), 'bootstrap replicate lacks a task')
    result = {}
    for comparator in ('recent', 'entropy'):
        difference = arrays['relative_gate']-arrays[comparator]
        sums = np.asarray([[difference[[i for i in group if questions[i]['task'] == task]].sum(0)
                            for task in TASKS] for group in groups])
        point = sums.sum(0)/counts.sum(0)[:, None]
        draws = sums[sample].sum(1)/denominator[:, :, None]
        metrics = {}
        for col, metric in enumerate(('upstream', 'strict')):
            metrics[metric] = {}
            for category, selected in (('backward', slice(0, 3)), ('realtime', slice(3, 9))):
                samples = 100*draws[:, selected, col].mean(1)
                metrics[metric][category] = {'delta_pp': float(100*point[selected, col].mean()),
                    'ci95_pp': np.quantile(samples, [.025, .975]).tolist(),
                    'ci97_5_pp': np.quantile(samples, [.0125, .9875]).tolist()}
            samples = 50*(draws[:, :3, col].mean(1)+draws[:, 3:, col].mean(1))
            metrics[metric]['MC_two_category_average'] = {
                'delta_pp': float(50*(point[:3, col].mean()+point[3:, col].mean())),
                'ci95_pp': np.quantile(samples, [.025, .975]).tolist()}
        result[f'relative_gate_minus_{comparator}'] = metrics
    return result


def replay_ovo(root, parameters):
    """First compute every new route without opening label-containing data.json."""
    inputs, proof = read(root/'inputs.json'), read(root/'independent-verification.json')
    identity(inputs)
    require(read(root/'status.json')['stage'] == 'completed' and proof['verified'] is True
            and proof['inputs'] == inputs['id'] and proof['question_records'] == 674
            and proof['source_records'] == 260, 'completed independently verified OVO parent required')
    require(proof['report_sha256'] == sha(root/'report.json'), 'OVO independent proof/report mismatch')
    old_report = read(root/'report.json')
    receipts = old_report['source_receipts']
    require(len(receipts) == len(list((root/'full/sources').glob('*.json'))) == 260,
            'full OVO source receipts required')
    records, source_files = {}, {}
    # No access to old_report scores or contrasts; only hashes and complete sources.
    for relative, checksum in receipts.items():
        path = Path(relative)
        require(path.resolve().is_relative_to((root/'full/sources').resolve()) and sha(path) == checksum,
                'OVO source receipt mismatch')
        source = read(path)
        require(source['completed'] is True and source['inputs'] == inputs['id'],
                'incomplete/changed OVO source')
        source_files[source['source_key']] = source
        qs = source['questions']
        difference = np.asarray([feature_difference(q['features']['recent'], q['features']['history']) for q in qs])
        utilities = predict_relative(parameters, difference)
        for q, utility in zip(qs, utilities, strict=True):
            require(q['id'] not in records and q['completed'] is True
                    and q['inputs'] == inputs['id'], 'OVO QA identity/completion mismatch')
            choose = bool(utility > THRESHOLD)
            recent = q['predictions']['recent']
            history = q['predictions']['history']
            entropy = q['features']['history']['features'][32] < q['features']['recent']['features'][32]
            require(entropy == q['entropy_use_history'], 'frozen entropy choice mismatch')
            records[q['id']] = {'id': q['id'], 'source_key': q['source_key'],
                'video_sha256': q['video_sha256'], 'predicted_utility': float(utility),
                'use_history': choose, 'entropy_use_history': entropy,
                'responses': {'recent': recent['response'], 'history': history['response'],
                              'relative_gate': (history if choose else recent)['response'],
                              'entropy': (history if entropy else recent)['response']}}
    require(len(records) == 674 and len(source_files) == 260, 'OVO 674/260 coverage mismatch')
    prelabel = {'routes_fixed_without_OVO_label_data': True, 'questions': len(records),
                'routes_sha256': digest([{k: row[k] for k in ('id', 'source_key', 'predicted_utility', 'use_history')}
                                        for row in sorted(records.values(), key=lambda q: q['id'])]),
                'label_data_opened_unix': time.time()}
    # The fitted weights and all674 routes are fixed before this first label read.
    base = Path(inputs['reference_root'])
    require(sha(base/'data.json') == inputs['reference_data_sha256'], 'OVO label/data bytes changed')
    data = read(base/'data.json')
    identity(data)
    require(data['id'] == inputs['reference_data_id'], 'OVO label/data identity changed')
    questions, rows, byte_ids = [], [], []
    for source in data['sources']:
        saved = source_files[source['source_key']]
        require(saved['video_sha256'] == source['video_sha256']
                and len(saved['questions']) == len(source['queries']), 'OVO source/data mismatch')
        for q in source['queries']:
            row = records[q['id']]
            require(row['source_key'] == source['source_key']
                    and row['video_sha256'] == source['video_sha256'] and q['task'] in TASKS,
                    'OVO question/source/task mismatch')
            questions.append(q)
            rows.append(row)
            byte_ids.append(source['video_sha256'])
    require(len(questions) == 674, 'OVO score population differs')
    responses = {arm: [row['responses'][arm] for row in rows] for arm in ARMS}
    scores, arrays, invalid = ovo_scores(questions, responses)
    # Verify that replay baselines retain their independently checked old macros.
    for arm in ('recent', 'history', 'entropy'):
        for category in ('backward', 'realtime'):
            for metric in ('upstream_percent', 'strict_percent'):
                require(abs(scores[arm]['category_macros'][category][metric]
                            - old_report['scores'][arm]['category_macros'][category][metric]) <= 1e-9,
                        'reused baseline scoring differs')
    result = {'questions': 674, 'sources': 260, 'scores': scores,
              'contrasts': ovo_contrasts(questions, arrays, byte_ids),
              'relative_history_questions': sum(row['use_history'] for row in rows),
              'relative_history_by_task': {task: sum(row['use_history'] for q, row in zip(questions, rows, strict=True)
                                                    if q['task'] == task) for task in TASKS},
              'format_invalid_counts': invalid, 'prelabel_freeze': prelabel,
              'source_receipts': receipts, 'parent_inputs': inputs['id'],
              'parent_report_sha256': sha(root/'report.json'),
              'parent_independent_proof_sha256': sha(root/'independent-verification.json'),
              'bootstrap': {'draws': 10000, 'seed': 7, 'clusters': 260,
                            'unit': 'exact video bytes; task macros'},
              'new_model_forwards': 0, 'reused_verified_unique_branch_generations': 1348,
              'official_overall': None, 'scope': SCOPE}
    public_routes = [{k: v for k, v in row.items() if k != 'responses'} for row in rows]
    return result, public_routes


def run(train_root, ovo_root, out):
    out.mkdir(parents=True, exist_ok=True)
    require(not (out/'report.json').exists(), 'completed output exists; do not overwrite')
    sources, native_lineage = load_native(train_root)
    training = [s for s in sources if s['split'] == 'train']
    validation = [s for s in sources if s['split'] == 'validation']
    parameters = fit_training_partition(sources)
    gate = {**parameters, 'method': 'raw_paired_difference_fixed_ridge_v1',
            'feature_names': ['history-minus-recent.'+name for name in NAMES],
            'direction': 'raw history minus recent before shared scaling',
            'normalization': 'TRAIN equal-source RMS, no mean subtraction; exact zero scales become one',
            'fit_target': 'clip(recent_answer_mean_CE-history_answer_mean_CE,-5,+5)',
            'pair_augmentation_equivalence': 'both(d,+utility)and(-d,-utility)withhalfweights; interceptexactzero',
            'train_sources': len(training), 'native_validation_sources': len(validation),
            'native_train_source_ids_sha256': digest([s['source_id'] for s in training]),
            'native_train_question_ids_sha256': digest([s['question_ids'] for s in training]),
            'native_parent_inputs': native_lineage['inputs'],
            'native_parent_report_sha256': native_lineage['report_sha256'],
            'feature_receipts_sha256': digest(native_lineage['feature_receipts']),
            'script_sha256': sha(__file__), 'variant_count': 1, 'hyperparameter_search': False,
            'OVO_used_for_parameter_updates': False, 'validation_used_for_parameter_updates': False,
            'scope': SCOPE}
    gate['id'] = digest(gate)
    if (out/'gate.json').exists():
        require(read(out/'gate.json') == gate, 'preexisting fitted gate differs')
    else:
        atomic_json(out/'gate.json', gate)
    frozen_sha, frozen_unix = sha(out/'gate.json'), time.time()
    atomic_json(out/'fit-stage.json', {'stage': 'gate_frozen_before_OVO_features_or_labels',
        'gate_id': gate['id'], 'gate_sha256': frozen_sha, 'frozen_unix': frozen_unix,
        'training_sources': 128, 'native_validation_sources': 32, 'OVO_labels_opened': False,
        'scope': SCOPE})
    native = {'train': native_result(training, parameters, intervals=False),
              'validation': native_result(validation, parameters, intervals=True),
              'lineage': native_lineage, 'scope': 'Reused native source holdout CE, adaptive development.'}
    ovo, routing = replay_ovo(ovo_root, parameters)
    require(frozen_unix <= ovo['prelabel_freeze']['label_data_opened_unix'], 'OVO labels opened before gate seal')
    require(sha(out/'gate.json') == frozen_sha, 'new gate changed during replay')
    require(sha(train_root/'report.json') == native_lineage['report_sha256']
            and all(sha(train_root/name) == checksum for name, checksum in native_lineage['feature_receipts'].items()),
            'native source artifacts changed during replay')
    require(sha(ovo_root/'report.json') == ovo['parent_report_sha256']
            and all(sha(name) == checksum for name, checksum in ovo['source_receipts'].items()),
            'OVO source artifacts changed during replay')
    atomic_json(out/'routing.private.json', routing)
    result = {'completed': True, 'completed_unix': time.time(), 'gate_id': gate['id'],
              'gate_sha256': frozen_sha, 'gate_frozen_before_OVO_features_and_labels': True,
              'routing_artifact_sha256': sha(out/'routing.private.json'),
              'native': native, 'OVO': ovo, 'code_sha256': sha(__file__),
              'new_model_forwards': 0, 'parameter_variants': 1,
              'hyperparameter_search': False, 'scope': SCOPE}
    atomic_json(out/'report.json', result)
    print(json.dumps({'completed': True, 'gate_id': gate['id'], 'gate_sha256': frozen_sha,
          'native_validation': native['validation'],
          'OVO_scores': ovo['scores'], 'OVO_contrasts': ovo['contrasts'],
          'OVO_history_questions': ovo['relative_history_questions'], 'scope': SCOPE},
          ensure_ascii=False, allow_nan=False), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-root', required=True, type=Path)
    parser.add_argument('--ovo-root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'.replay.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.train_root.resolve(), args.ovo_root.resolve(), args.out.resolve())
