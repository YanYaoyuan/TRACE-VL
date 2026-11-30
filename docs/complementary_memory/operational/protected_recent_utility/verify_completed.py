"""Independent completed-pilot audit; no project imports or model forwards.

Run on the A100 host with its existing NumPy environment. This verifies stored
features, lineage, fitting and statistics; it does not regenerate visual values
or language-model losses, or certify native QA grounding.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = ('recent', 'history', 'gate', 'entropy', 'answer_aware_CE_oracle')
FEATURE_NAMES = [*[f'prompt_projection_{i}' for i in range(32)],
                 'full_vocab_entropy', 'top1_logprob', 'top1_top2_logprob_gap']


def require(value, message):
    if not value:
        raise AssertionError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def read(path):
    def invalid(value):
        raise ValueError(f'nonfinite JSON constant {value}')
    return json.loads(Path(path).read_text(), parse_constant=invalid)


class Comparisons:
    def __init__(self):
        self.count, self.maximum = 0, 0.

    def close(self, actual, expected, label, tolerance=1e-10):
        actual, expected = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        require(actual.shape == expected.shape, f'{label}: shape mismatch')
        require(np.isfinite(actual).all() and np.isfinite(expected).all(), f'{label}: nonfinite')
        error = float(np.max(np.abs(actual - expected), initial=0.))
        require(error <= tolerance, f'{label}: error {error} exceeds {tolerance}')
        self.count += actual.size
        self.maximum = max(self.maximum, error)


def audit(root):
    tick = time.monotonic()
    comparisons = Comparisons()
    inputs, gate, report = [read(root / name) for name in ('inputs.json', 'gate.json', 'report.json')]
    status = read(root / 'status.json')
    require(status['stage'] == 'completed' and report['completed'] is True, 'full run incomplete')
    require(inputs['id'] == digest({k: v for k, v in inputs.items() if k != 'id'}), 'input identity')
    require(gate['id'] == digest({k: v for k, v in gate.items() if k != 'id'}), 'gate identity')
    input_sha, gate_sha, report_sha = [file_sha(root / name)
                                     for name in ('inputs.json', 'gate.json', 'report.json')]
    require(gate['inputs'] == report['inputs'] == status['inputs'] == inputs['id'], 'bound input ID')
    require(gate['inputs_sha256'] == report['inputs_sha256'] == input_sha, 'input byte hash')
    require(report['gate_id'] == gate['id'] and report['gate_sha256'] == gate_sha, 'bound fitted gate')
    require(gate['validation_used_for_parameter_updates'] is False
            and report['validation_used_for_parameter_updates'] is False, 'validation fitting flag')
    require(gate['hyperparameter_search'] is False and report['hyperparameter_search'] is False,
            'hyperparameter search flag')
    require(gate['model_forwards'] == 0 and gate['intercept_penalized'] is False, 'fitter definition')
    require(report['official_overall'] is None, 'not an official benchmark outcome')
    config = inputs['config']
    require(config == {'train_sources': 128, 'validation_sources': 32, 'projection_dim': 32,
                       'projection_seed': 17, 'ridge': 1., 'utility_threshold': .05,
                       'fit_target_clip': 5., 'pixels': 65536, 'recent_dense_steps': 2,
                       'history_pooled_recent': 8, 'history_pooled_capacity': 32,
                       'history_seed': 17, 'LM_frozen': True}, 'frozen configuration')
    require(gate['threshold'] == .05 and gate['ridge_lambda'] == 1., 'fixed fitting choices')
    for name, expected in inputs['code'].items():
        path = (root / name).resolve()
        require(path.is_relative_to(root.resolve()), 'code path escapes root')
        require(file_sha(path) == expected, f'code hash changed: {name}')
    for name, expected in inputs['model_identity'].items():
        require(file_sha(Path(inputs['model']) / name) == expected, f'model hash changed: {name}')
    manifest = Path(inputs['manifest'])
    require(file_sha(manifest) == inputs['manifest_sha256'], 'training manifest byte hash')
    require(file_sha(manifest.parent / 'report.json') == inputs['data_qualification_sha256'],
            'qualified training data receipt')
    manifest_rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    require(len(manifest_rows) == 5082, 'manifest QA coverage')
    manifest_groups = defaultdict(list)
    for row in manifest_rows:
        manifest_groups[row['source_id']].append(row)
    require(len(manifest_groups) == 1024, 'manifest source coverage')
    expected = {row['source_id']: row for row in inputs['sources']}
    require(len(expected) == len(inputs['sources']) == 160, 'selected source coverage')
    require(len({row['source_group_id'] for row in expected.values()}) == 160,
            'uploader/source groups cross the split')
    require(len({row['video_sha256'] for row in expected.values()}) == 160,
            'exact bytes cross the split')
    require(sum(row['split'] == 'train' for row in expected.values()) == 128
            and sum(row['split'] == 'validation' for row in expected.values()) == 32, 'split sizes')
    require(inputs['splits'] == {key: row['split'] for key, row in expected.items()}, 'split mapping')
    require(sorted(sum(inputs['shards'], [])) == sorted(expected), 'worker source coverage')
    selected_order = inputs['sources']
    selection_ranks = [digest(['TRACEVL_PROTECTED_UTILITY_SPLIT_20261130', row['source_group_id'],
                              row['video_sha256']]) for row in selected_order]
    require(selection_ranks == sorted(selection_ranks), 'metadata-only selected source ordering')
    require(all(row['split'] == ('train' if i < 128 else 'validation')
                for i, row in enumerate(selected_order)), 'metadata-only train/validation boundary')
    feature_paths = sorted((root / 'features').glob('*.json'))
    require(len(feature_paths) == 160, 'complete atomic source features required')
    require(len(report['feature_receipts']) == 160, 'feature receipt coverage')
    sources, receipts, global_questions = [], {}, set()
    media_files, metadata_files = set(), set()
    for path in feature_paths:
        record = read(path)
        key = record['source_id']
        require(key in expected, 'unselected source feature')
        wanted = expected[key]
        require(path.name == digest(key) + '.json', 'source feature filename identity')
        require(record['complete'] is True and record['inputs'] == inputs['id'], 'atomic source identity')
        for field in ('source_group_id', 'video_sha256', 'split'):
            require(record[field] == wanted[field], f'source {field} identity')
        relative = str(path.relative_to(root))
        receipts[relative] = file_sha(path)
        require(report['feature_receipts'].get(relative) == receipts[relative], 'feature byte hash')
        records = sorted(manifest_groups[key], key=lambda row: row['id'])
        require({row['id'] for row in records} == set(wanted['question_ids']), 'manifest QA identities')
        require(all(row['source_group_id'] == wanted['source_group_id']
                    and row['video_sha256'] == wanted['video_sha256']
                    and row['split'] == 'candidate_train_scale'
                    and row['evidence_intervals'] is None
                    and row['memory_necessity_verified'] is False for row in records), 'native TRAIN provenance')
        row = records[0]
        require(file_sha(row['video']) == row['video_sha256'], 'selected video bytes changed')
        require(file_sha(row['metadata']) == row['metadata_sha256'], 'selected PTS metadata changed')
        media_files.add(row['video'])
        metadata_files.add(row['metadata'])
        metadata = read(row['metadata'])
        pts = [float(frame['best_effort_timestamp_time']) for frame in metadata['frames']]
        require(pts and abs(pts[0]) <= .001 and all(math.isfinite(t) for t in pts)
                and all(a < b for a, b in zip(pts, pts[1:])), 'strict native PTS')
        end = min(float(row['query_time']), pts[-1])
        chosen = sorted({max(0, bisect.bisect_right(pts, k * .5) - 1)
                         for k in range(math.floor((end + 1e-8) / .5) + 1)})
        chosen = chosen[:len(chosen) // 2 * 2]
        require(record['frame_indices'] == chosen, 'causal frame sampling differs')
        comparisons.close(record['frame_times'], np.asarray(pts)[chosen].reshape(-1, 2), 'frame PTS')
        require(record['prefix_steps'] == len(chosen) // 2 == inputs['source_steps'][key], 'prefix coverage')
        require(record['recent']['seen'] == record['recent']['kv_steps'] == 2, 'dense recent budget')
        require(record['history']['seen'] == record['prefix_steps']
                and record['history']['kv_steps'] == 40, 'history budget')
        questions = sorted(record['questions'], key=lambda question: question['id'])
        require([q['id'] for q in questions] == sorted(wanted['question_ids']), 'feature QA coverage')
        xs, recent_losses, history_losses, entropies = [], [], [], []
        for question in questions:
            require(question['id'] not in global_questions, 'duplicate QA identity')
            global_questions.add(question['id'])
            branches = [question[arm] for arm in ('recent', 'history')]
            for branch in branches:
                require(branch['feature_names'] == FEATURE_NAMES, 'gold-free named feature contract')
                require(branch['projection_dim'] == 32 and branch['projection_seed'] == 17,
                        'fixed projection definition')
                require(branch['live_stream_unchanged'] is True, 'live cache invariance receipt')
                values = np.asarray(branch['features'], dtype=float)
                require(values.shape == (35,) and np.isfinite(values).all(), 'finite branch features')
                require(abs(float(np.linalg.norm(values[:32])) - 1.) <= 1e-5, 'projected feature normalization')
                require(values[32] >= 0 and values[33] <= 0 and values[34] >= 0, 'full-vocabulary statistics')
                require(math.isfinite(branch['answer_mean_ce']) and branch['answer_mean_ce'] >= 0,
                        'finite answer CE')
                require(type(branch['answer_tokens']) is int and 0 < branch['answer_tokens'] <= 512,
                        'complete bounded supplied answer')
            require(branches[0]['answer_tokens'] == branches[1]['answer_tokens']
                    and branches[0]['question_tail_tokens'] == branches[1]['question_tail_tokens'],
                    'paired question and answer token counts')
            xs.append([*branches[0]['features'], *branches[1]['features']])
            recent_losses.append(branches[0]['answer_mean_ce'])
            history_losses.append(branches[1]['answer_mean_ce'])
            entropies.append([branch['features'][32] for branch in branches])
        sources.append({**wanted, 'question_ids': [q['id'] for q in questions], 'x': np.asarray(xs),
                        'recent': np.asarray(recent_losses), 'history': np.asarray(history_losses),
                        'entropy': np.asarray(entropies)})
    require(receipts == report['feature_receipts'], 'full feature receipt mapping')
    require(len(global_questions) == 800, 'complete 800-QA population')
    sources.sort(key=lambda row: row['source_id'])
    training = [row for row in sources if row['split'] == 'train']
    validation = [row for row in sources if row['split'] == 'validation']
    joined_names = [f'{arm}.{name}' for arm in ('recent', 'history') for name in FEATURE_NAMES]
    require(gate['feature_names'] == joined_names, 'joined router feature order')
    require(gate['train_source_ids_sha256'] == digest([row['source_id'] for row in training])
            and gate['validation_source_ids_sha256'] == digest([row['source_id'] for row in validation]),
            'fitted source identities')
    require(gate['train_question_ids_sha256'] == digest([row['question_ids'] for row in training]),
            'fitted QA identities')
    require(gate['feature_receipts_sha256'] == digest(receipts), 'bound feature receipts')
    # Independent source-moment computation and augmented least-squares solve.
    x = np.concatenate([row['x'] for row in training])
    target = np.concatenate([np.clip(row['recent'] - row['history'], -5., 5.) for row in training])
    weights = np.concatenate([np.full(len(row['x']), 1. / (128 * len(row['x']))) for row in training])
    means = np.stack([row['x'].mean(0) for row in training]).mean(0)
    variance = np.stack([((row['x'] - means) ** 2).mean(0) for row in training]).mean(0)
    scales = np.sqrt(variance)
    scales[scales < 1e-12] = 1.
    intercept = float(np.mean([np.clip(row['recent'] - row['history'], -5., 5.).mean()
                               for row in training]))
    standardized = (x - means) / scales
    design = np.concatenate((np.sqrt(weights[:, None]) * standardized, np.eye(70)), axis=0)
    targets = np.concatenate((np.sqrt(weights) * (target - intercept), np.zeros(70)))
    coefficients = np.linalg.lstsq(design, targets, rcond=None)[0]
    comparisons.close(gate['means'], means, 'training-only means', 1e-9)
    comparisons.close(gate['scales'], scales, 'training-only scales', 1e-9)
    comparisons.close(gate['coefficients'], coefficients, 'independent SVD ridge coefficients', 1e-9)
    comparisons.close(gate['intercept'], intercept, 'source-balanced intercept', 1e-9)

    def evaluate(group):
        rows, decisions = [], []
        for source in group:
            predicted = (source['x'] - means) / scales @ coefficients + intercept
            stored_prediction = ((source['x'] - gate['means']) / gate['scales']) @ gate['coefficients'] + gate['intercept']
            choose = predicted > .05
            require(np.array_equal(choose, stored_prediction > .05), 'SVD/serialized routing decisions differ')
            entropy_choice = source['entropy'][:, 1] < source['entropy'][:, 0]
            r, h = source['recent'], source['history']
            values = np.column_stack((r, h, np.where(choose, h, r), np.where(entropy_choice, h, r), np.minimum(r, h)))
            rows.append(values.mean(0))
            decisions.append((choose, entropy_choice, predicted, r - h))
        return np.asarray(rows), decisions

    train_values, train_decisions = evaluate(training)
    valid_values, valid_decisions = evaluate(validation)
    for split, group, values, decisions in [('train', training, train_values, train_decisions),
                                            ('validation', validation, valid_values, valid_decisions)]:
        saved = report[split]
        require(saved['sources'] == len(group) and saved['questions'] == sum(len(r['x']) for r in group),
                f'{split} aggregate population')
        for index, arm in enumerate(ARMS):
            comparisons.close(saved['source_mean_answer_token_CE'][arm], values[:, index].mean(),
                              f'{split} {arm} mean')
        comparisons.close(saved['source_mean_gate_history_fraction'], np.mean([d[0].mean() for d in decisions]),
                          f'{split} history route rate')
        comparisons.close(saved['source_mean_entropy_history_fraction'], np.mean([d[1].mean() for d in decisions]),
                          f'{split} entropy route rate')
    require(len(report['validation_source_scores']) == 32, 'validation source score coverage')
    for source, values, decision, saved in zip(validation, valid_values, valid_decisions,
                                               report['validation_source_scores'], strict=True):
        require(saved['source_id_sha256'] == digest(source['source_id'])
                and saved['source_group_id_sha256'] == digest(source['source_group_id'])
                and saved['video_sha256'] == source['video_sha256']
                and saved['questions'] == len(source['x']), 'validation source binding')
        for index, arm in enumerate(ARMS):
            comparisons.close(saved['mean_answer_token_CE'][arm], values[index], f'source {arm}')
        comparisons.close(saved['gate_history_fraction'], decision[0].mean(), 'source gate rate')
        comparisons.close(saved['entropy_history_fraction'], decision[1].mean(), 'source entropy rate')
    # Independent matrix/multiplicity bootstrap rather than indexed resampled arrays.
    byte_ids = sorted({source['video_sha256'] for source in validation})
    clusters = [np.flatnonzero([source['video_sha256'] == key for source in validation]) for key in byte_ids]
    cluster_sums = np.stack([valid_values[indices].sum(0) for indices in clusters])
    cluster_sizes = np.asarray([len(indices) for indices in clusters])
    sampled = np.random.default_rng(7).integers(0, len(clusters), size=(10000, len(clusters)))
    multiplicity = np.zeros((10000, len(clusters)), dtype=np.int64)
    np.add.at(multiplicity, (np.arange(10000)[:, None], sampled), 1)
    draws = (multiplicity @ cluster_sums) / (multiplicity @ cluster_sizes)[:, None]
    for index, arm in enumerate(ARMS):
        wanted = report['validation']['delta_minus_recent'][arm]
        comparisons.close(wanted['mean'], (valid_values[:, index] - valid_values[:, 0]).mean(),
                          f'{arm} paired mean')
        comparisons.close(wanted['CI95'], np.quantile(draws[:, index] - draws[:, 0], [.025, .975]),
                          f'{arm} paired CI')
    require(report['validation']['bootstrap']['clusters'] == len(clusters)
            and report['validation']['bootstrap']['draws'] == 10000
            and report['validation']['bootstrap']['seed'] == 7, 'bootstrap identity')

    def contrast(first, second):
        return {'mean': float((valid_values[:, first] - valid_values[:, second]).mean()),
                'CI95': np.quantile(draws[:, first] - draws[:, second], [.025, .975]).tolist()}

    best_fixed = int(np.argmin(valid_values[:, :2].mean(0)))
    chosen = np.concatenate([d[0] for d in valid_decisions])
    utility = np.concatenate([d[3] for d in valid_decisions])
    require(file_sha(root / 'inputs.json') == input_sha and file_sha(root / 'report.json') == report_sha
            and file_sha(root / 'gate.json') == gate_sha, 'top-level artifacts changed during verification')
    require(all(file_sha(root / name) == checksum for name, checksum in receipts.items()),
            'source features changed during verification')
    result = {'verified': True, 'inputs': inputs['id'], 'report_sha256': report_sha, 'gate_sha256': gate_sha,
              'checked_unix': time.time(), 'seconds': time.monotonic() - tick,
              'source_records': 160, 'train_sources': 128, 'validation_sources': 32, 'question_records': 800,
              'feature_receipt_hashes': len(receipts), 'model_file_hashes': len(inputs['model_identity']),
              'source_code_hashes': len(inputs['code']), 'selected_media_hashes': len(media_files),
              'selected_metadata_hashes': len(metadata_files), 'numeric_checks': comparisons.count,
              'maximum_numeric_difference': comparisons.maximum, 'independent_ridge_solver': 'augmented weighted SVD least squares',
              'independent_bootstrap': 'cluster multiplicities matrix multiplication',
              'validation_gate_minus_history': contrast(2, 1),
              'validation_gate_minus_recent': contrast(2, 0),
              'validation_oracle_minus_best_fixed': contrast(4, best_fixed),
              'posthoc_best_fixed': ARMS[best_fixed],
              'best_fixed_definition': 'constant arm with lower observed validation source-mean CE, held fixed in bootstrap; exploratory',
              'validation_utility_counts': {'questions': len(utility), 'history_lower_CE': int((utility > 0).sum()),
                  'recent_lower_CE': int((utility < 0).sum()), 'equal_CE': int((utility == 0).sum()),
                  'gate_chose_history': int(chosen.sum()),
                  'gate_chose_history_when_history_lower_CE': int((chosen & (utility > 0)).sum()),
                  'gate_chose_history_when_recent_lower_CE': int((chosen & (utility < 0)).sum())},
              'model_forwards': 0, 'project_imports': 0, 'official_overall': None,
              'scope': 'Independent stored-feature/lineage/fit/statistic verification only. No model re-forward, pixel regeneration, verified grounding, public accuracy or long-stream numerical-equivalence claim.'}
    destination = root / 'independent-verification.json'
    temporary = destination.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(temporary, destination)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root), sort_keys=True, allow_nan=False), flush=True)
