"""Independent A100 CPU audit of the complete fixed-final128 NExT-QA matrix.

Reads saved outputs and loads only the local tokenizer, never model weights.
No scoring of incomplete matrices or the held OVO cohort is performed. It does
not import the project's scorer, bootstrap, model wrapper or evaluation queue.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path


ARMS = ('t1', 'plain', 't0', 'original_mixed', 'original_full32')
TRAINED = {'t1': 'causal-memory', 'plain': 'none', 't0': 'causal'}
NEXT_SHA = '6acb39f456bec3513b4b61d6d073f2f0f12de8056b86cf6b6b400a16a55f17ac'
QUESTIONS, SOURCES, SEED, DRAWS = 1744, 200, 23, 4000
TOLERANCE = 1e-10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    target = Path(path)
    temporary = target.with_name(target.name + '.partial')
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, target)


def close(left, right, label):
    if isinstance(left, bool):
        require(type(right) is bool and left == right, 'boolean mismatch: ' + label)
    elif isinstance(left, (int, float)):
        require(isinstance(right, (int, float)) and not isinstance(right, bool)
                and math.isfinite(left) and math.isfinite(right)
                and abs(left - right) <= TOLERANCE, f'numeric mismatch: {label}: {left} != {right}')
    elif isinstance(left, list):
        require(isinstance(right, list) and len(left) == len(right), 'list mismatch: ' + label)
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            close(a, b, f'{label}[{index}]')
    else:
        require(left == right, f'value mismatch: {label}: {left!r} != {right!r}')


def identity(value, label):
    expected = hashlib.sha256(json.dumps({k: v for k, v in value.items() if k != 'id'},
                                       sort_keys=True).encode()).hexdigest()
    require(value.get('id') == expected, 'run ID digest mismatch: ' + label)


def manifest(path):
    rows, seen = [], set()
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        require(row['id'] not in seen, 'duplicate manifest ID: ' + row['id'])
        seen.add(row['id'])
        require(row['split'] == 'val', 'unexpected non-validation row')
        require(isinstance(row['options'], list) and 2 <= len(row['options']) <= 26
                and type(row['answer']) is int and 0 <= row['answer'] < len(row['options']),
                'invalid MC annotation: ' + row['id'])
        row['video'] = str((Path(path).parent / row['video']).resolve())
        rows.append(row)
    require(len(rows) == QUESTIONS, f'incomplete manifest: {len(rows)}/{QUESTIONS}')
    return rows


def evaluation_order(rows):
    # Independently reproduce the evaluator's source round-robin; the primary
    # bootstrap below deliberately retains the ORIGINAL MANIFEST insertion order.
    groups = {}
    for row in rows:
        groups.setdefault(row.get('source_group', row['video']), []).append(row)
    queues = [sorted(groups[key], key=lambda row: row['id']) for key in sorted(groups)]
    return [queue[index]['id'] for index in range(max(map(len, queues)))
            for queue in queues if index < len(queue)]


def strict(text, row):
    require(isinstance(text, str), 'saved answer is not text: ' + row['id'])
    match = re.fullmatch(r'\s*([A-Z])[.)]?\s*', text)
    choice = ord(match[1]) - ord('A') if match else None
    valid = choice is not None and 0 <= choice < len(row['options'])
    return bool(valid and choice == row['answer']), bool(valid)


def bootstrap(rows, left, right):
    import numpy as np

    groups = {}
    for row in rows:  # Same frozen row order as original report(), not prediction order.
        key = row.get('source_group', row['video'])
        item = groups.setdefault(key, [0, 0])
        item[0] += int(strict(left[row['id']]['answer'], row)[0])
        item[0] -= int(strict(right[row['id']]['answer'], row)[0])
        item[1] += 1
    require(len(groups) == SOURCES, f'bootstrap sources differ: {len(groups)}/{SOURCES}')
    totals = np.asarray(list(groups.values()), dtype=np.int64)
    rng = np.random.default_rng(SEED)
    sampled = totals[rng.integers(len(totals), size=(DRAWS, len(totals)))].sum(axis=1)
    interval = np.quantile(100 * sampled[:, 0] / sampled[:, 1], [.025, .975]).tolist()
    return {'n': len(rows), 'source_videos': len(groups),
            'delta_pp': float(100 * totals[:, 0].sum() / totals[:, 1].sum()),
            'ci95_pp': interval, 'bootstrap_samples': DRAWS, 'seed': SEED}


def preflight(root):
    needed = [root / name for name in ('evaluation_report.json', 'evaluation_runtime.json',
              'evaluation_qualification.json', 'evaluation_inputs.json', 'evaluation_checkpoints.json',
              'eval_protocol.json')]
    for arm in ARMS:
        folder = root / 'eval' / 'nextqa' / arm
        needed.extend(folder / name for name in ('run.json', 'report.json', 'predictions.jsonl'))
        needed.extend(folder / f'shard-{index}.json' for index in range(4))
    missing = [str(path) for path in needed if not path.is_file()]
    require(not missing, 'incomplete final matrix; missing files: ' + ', '.join(missing))


def audit(root, descriptive=False):
    preflight(root)  # No partial result or tokenizer load before full coverage exists.
    protocol = read(root / 'eval_protocol.json')
    runtime = read(root / 'evaluation_runtime.json')
    published = read(root / 'evaluation_report.json')
    qualification = read(root / 'evaluation_qualification.json')
    inputs = read(root / 'evaluation_inputs.json')
    checkpoint_receipts = read(root / 'evaluation_checkpoints.json')
    fingerprints = {}

    def bind(path, expected=None):
        digest = sha(path)
        if expected is not None:
            require(digest == expected, 'file SHA mismatch: ' + str(path))
        fingerprints[str(path)] = digest
        return digest

    protocol_sha = bind(root / 'eval_protocol.json')
    require(protocol['benchmarks']['nextqa'] == {'questions': QUESTIONS, 'sha256': NEXT_SHA},
            'frozen NExT-QA population differs')
    require(protocol['interval'] == {'resampling_unit': 'source-video', 'samples': DRAWS,
                                     'seed': SEED, 'confidence': .95}, 'bootstrap protocol differs')
    require(protocol['generation']['strategy'] == 'greedy'
            and protocol['generation']['max_new_tokens'] == 8, 'generation protocol differs')
    close(protocol_sha, runtime['root_protocol_sha256'], 'runtime protocol')
    close(protocol_sha, published['protocol_sha256'], 'published protocol')
    for key, name in (('runtime_sha256', 'evaluation_runtime.json'),
                      ('qualification_sha256', 'evaluation_qualification.json'),
                      ('checkpoints_sha256', 'evaluation_checkpoints.json')):
        bind(root / name, inputs[key])
    close(protocol_sha, inputs['protocol_sha256'], 'input protocol')
    bind(root / 'evaluate_queue.py', runtime['queue_sha256'])
    source = Path(runtime['source'])
    for name, digest in runtime['source_code'].items():
        bind(source / name, digest)
    require(runtime['arms'] == list(ARMS) and runtime['trained_arms'] == TRAINED
            and runtime['fixed_checkpoint_update'] == 128, 'runtime model matrix differs')
    manifest_path = Path(runtime['manifests']['nextqa']['path'])
    bind(manifest_path, NEXT_SHA)
    rows = manifest(manifest_path)
    ids = {row['id'] for row in rows}
    ordered_ids = evaluation_order(rows)
    require(len({row.get('source_group', row['video']) for row in rows}) == SOURCES,
            'manifest does not contain200 bootstrap sources')
    require(qualification['cohorts']['nextqa']['qualified'] is True,
            'NExT-QA cohort is held; no primary conclusion available')
    held = qualification['cohorts']['ovo']
    require(held['qualified'] is False and held['expected_questions'] == 674
            and held['actual_questions'] == 674 and held['failure_count'] == 12
            and sum(item['dataset'] == 'ovo' for item in qualification['failures']) == 12,
            'OVO held12 inventory changed; do not substitute a662-row score')
    require(published['evaluated_datasets'] == ['nextqa'] and 'ovo' not in published['scores']
            and not published['secondary_ovo_strict'] and published['held_populations']['ovo'] == held
            and published['completed'] is False and published['qualified_cohorts_completed'] is True,
            'published report does not preserve the complete-cohort OVO hold')
    require(published['fixed_checkpoint_update'] == 128 and published['primary_decision_available'] is True
            and published['automatic_scale_up'] is False, 'published decision scope differs')

    # Verify local base/tokenizer files by bytes once; never deserialize weights.
    model_root = Path(runtime['model'])
    runs, predictions, training = {}, {}, {}
    model_identity = None
    for arm in ARMS:
        folder = root / 'eval' / 'nextqa' / arm
        run = read(folder / 'run.json')
        identity(run, arm)
        bind(folder / 'run.json')
        cfg = run['config']
        expected = dict(model=str(model_root), manifest=str(manifest_path), steps=16, pixels=65536,
                        pool_grid=[4, 4], recent_dense_steps=0 if arm == 'original_full32' else 2,
                        mode='full' if arm == 'original_full32' else 'grid', timestamp_policy='native-index-fps',
                        split='val', limit=0, max_new_tokens=8, shards=4, mc_choice_score=True)
        require(all(cfg.get(key) == value for key, value in expected.items())
                and not cfg.get('allow_short_prefix', False) and not cfg.get('temporal_off', False)
                and cfg.get('block_shuffle_seed') is None, 'evaluation input/intervention differs: ' + arm)
        require(run['protocol'] == 'core-native-qa-eval-v1' and run['manifest_sha256'] == NEXT_SHA
                and run['ids'] == ordered_ids, 'evaluation protocol/ordered IDs differ: ' + arm)
        if model_identity is None:
            model_identity = run['model']
            for name, digest in model_identity.items():
                target = Path(name)
                require(not target.is_absolute() and '..' not in target.parts, 'unsafe base-model file path')
                bind(model_root / target, digest)
        require(run['model'] == model_identity, 'base/tokenizer model identity differs: ' + arm)
        for name, digest in run['code'].items():
            target = (source / 'src/trace_vl/core_vlm' / name).resolve()
            relative = str(target.relative_to(source.resolve()))
            require(runtime['source_code'].get(relative) == digest, 'run/source binding differs: ' + arm + '/' + name)
        if arm in TRAINED:
            checkpoint = root / 'train' / arm / 'checkpoint-000128'
            require(cfg.get('checkpoint') == str(checkpoint), 'checkpoint path differs: ' + arm)
            train = read(checkpoint.parent / 'run.json')
            identity(train, 'training/' + arm)
            complete = read(checkpoint / 'complete.json')
            require(complete == run['adapter'] == checkpoint_receipts[arm]
                    and complete['run'] == train['id'] and complete['update'] == 128,
                    'final checkpoint/adapter receipt differs: ' + arm)
            require(train['config']['temporal'] == TRAINED[arm] and train['config']['updates'] == 128
                    and train['model'] == model_identity, 'training architecture/base differs: ' + arm)
            require({'training.pt', 'adapter/adapter_config.json', 'adapter/adapter_model.safetensors'}
                    <= set(complete['files']), 'incomplete adapter/state files: ' + arm)
            for name, digest in complete['files'].items():
                target = Path(name)
                require(not target.is_absolute() and '..' not in target.parts, 'unsafe checkpoint file path')
                bind(checkpoint / target, digest)
            bind(checkpoint / 'complete.json')
            bind(checkpoint.parent / 'run.json')
            training[arm] = train
        else:
            require(run['adapter'] is None and not cfg.get('checkpoint'), 'original reference has an adapter')
        results = [json.loads(line) for line in (folder / 'predictions.jsonl').read_text().splitlines() if line.strip()]
        require(len(results) == QUESTIONS and [result['id'] for result in results] == ordered_ids,
                'prediction coverage/order is incomplete or duplicated: ' + arm)
        mapped = {result['id']: result for result in results}
        require(set(mapped) == ids, 'prediction IDs differ: ' + arm)
        question_files = list((folder / 'questions').glob('*.json'))
        require(len(question_files) == QUESTIONS, 'per-question file coverage differs: ' + arm)
        for key, result in mapped.items():
            saved = folder / 'questions' / (hashlib.sha256(key.encode()).hexdigest() + '.json')
            require(saved.is_file() and read(saved) == result and result['run'] == run['id'],
                    'question-file/run binding differs: ' + arm + '/' + key)
        for index in range(4):
            shard = read(folder / f'shard-{index}.json')
            require(shard['completed'] is True and shard['run'] == run['id']
                    and shard['ids'] == ordered_ids[index::4], 'shard coverage differs: ' + arm)
        runs[arm], predictions[arm] = run, mapped
        bind(folder / 'predictions.jsonl')

    reference_train = training['plain']
    train_manifest = Path(reference_train['config']['manifest'])
    bind(train_manifest, reference_train['manifest_sha256'])
    require(qualification['training_manifest_sha256'] == reference_train['manifest_sha256'],
            'qualification is not bound to this TRAIN population')
    schedules, initial_lora = [], []
    for arm, train in training.items():
        require(all(train[key] == reference_train[key] for key in
                    ('model', 'manifest_sha256', 'ids', 'videos', 'world_size', 'objective')),
                'unmatched training population/base/objective: ' + arm)
        require({k: v for k, v in train['config'].items() if k != 'temporal'} ==
                {k: v for k, v in reference_train['config'].items() if k != 'temporal'}
                and train['world_size'] == 4 and train['initial_checkpoint'] is None,
                'training recipe or fresh-base initialization differs: ' + arm)
        for name, digest in train['code'].items():
            target = (source / 'src/trace_vl/core_vlm' / name).resolve()
            require(runtime['source_code'].get(str(target.relative_to(source.resolve()))) == digest,
                    'training source differs from pinned runtime: ' + arm + '/' + name)
        folder = root / 'train' / arm
        init = read(folder / 'initialization.json')
        require(init['run'] == train['id'], 'initialization run binding differs: ' + arm)
        initial_lora.append(init['lora_sha256'])
        metrics = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines() if line.strip()]
        require([entry['update'] for entry in metrics] == list(range(1, 129)),
                'training update coverage differs: ' + arm)
        schedules.append([[entry[key] for key in ('question_ids_by_rank', 'lr', 'answer_tokens',
                          'visual_tokens', 'dense_visual_tokens', 'historical_visual_tokens')] for entry in metrics])
        require(all(entry['lora_gradient_norm_after_clip'] > 0 and entry['lora_parameter_update_l2'] > 0
                    for entry in metrics), 'LM LoRA did not receive gradients/updates: ' + arm)
        if arm != 'plain':
            require(all(entry['temporal_gradient_norm_after_clip'] > 0
                        and entry['temporal_parameter_update_l2'] > 0 for entry in metrics),
                    'visual module did not receive gradients/updates: ' + arm)
        bind(folder / 'initialization.json')
        bind(folder / 'metrics.jsonl')
    require(len(set(initial_lora)) == 1 and all(schedule == schedules[0] for schedule in schedules),
            'initial LoRA or actual training samples/LR/token budgets are unmatched')

    # The existing execution chain is audited if present; it changes orchestration,
    # never the fixed model, population or generation identities above.
    for name in ('evaluation_execution_revision.json', 'evaluation_execution_revision_v2.json',
                 'evaluation_qualification_validation_v2.json'):
        if (root / name).exists():
            bind(root / name)
    if (root / 'evaluation_execution_revision_v2.json').exists():
        revision = read(root / 'evaluation_execution_revision_v2.json')
        bind(root / 'evaluation_execution_revision.json', revision['previous_execution_receipt_sha256'])
        bind(root / 'evaluation_qualification_validation_v2.json', revision['qualification_validation_receipt_sha256'])
        bind(root / 'evaluation_qualification.json', revision['original_qualification_sha256'])
        bind(root / 'evaluation_runtime.json', revision['original_runtime_sha256'])
        close(protocol_sha, revision['protocol_sha256'], 'V2 protocol')

    # Verify actual development bytes once in CPU workers, not with a PTS reprobe.
    videos = sorted({row['video'] for row in rows})
    require(len(videos) == SOURCES, 'NExT-QA actual video count differs')
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        hashes = dict(zip(videos, pool.map(sha, videos), strict=True))
    for video, digest in hashes.items():
        require(qualification['media'][video]['sha256'] == digest, 'qualified media bytes changed: ' + video)
        require(all(run['videos'].get(video) == digest for run in runs.values()), 'run/media identity differs: ' + video)

    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_root), local_files_only=True)
    stats, counts, per_task = {}, {}, {}
    shared = ('video_sha256', 'frame_indices', 'frame_times', 'decoded_rgb_sha256',
              'input_ids_sha256', 'timestamp_policy', 'timestamp_text_seconds', 'query_time', 'frame_hw')
    for arm in ARMS:
        correct = valid = choice_correct = stored_flag_mismatches = 0
        task_counts = {}
        for row in rows:
            key = row['id']
            result = predictions[arm][key]
            tokens = result['token_ids']
            require(isinstance(tokens, list) and len(tokens) <= 8
                    and all(type(token) is int and token >= 0 for token in tokens), 'invalid saved token IDs: ' + arm + '/' + key)
            require(tokenizer.decode(tokens, skip_special_tokens=True) == result['answer'],
                    'token IDs do not decode to saved answer: ' + arm + '/' + key)
            chosen = result['choice']
            require(type(chosen) is int and 0 <= chosen < len(row['options']), 'invalid auxiliary choice: ' + arm + '/' + key)
            hit, formatted = strict(result['answer'], row)
            correct += hit
            valid += formatted
            choice_correct += chosen == row['answer']
            stored_flag_mismatches += result.get('correct') != hit
            observation = result['observation']
            qualified = qualification['observations'][key]
            require(result['video'] == row['video'] and observation['video_sha256'] == hashes[row['video']],
                    'question/media source binding differs: ' + arm + '/' + key)
            flat_times = [value for pair in observation['frame_times'] for value in pair]
            indices = observation['frame_indices']
            require(indices == qualified['frame_indices'] and flat_times == qualified['frame_times']
                    and len(indices) == 32 and len(set(indices)) == 32
                    and all(a < b for a, b in zip(indices, indices[1:]))
                    and len(flat_times) == 32 and all(math.isfinite(t) for t in flat_times)
                    and all(a < b for a, b in zip(flat_times, flat_times[1:])),
                    '32-frame/PTS qualification differs: ' + arm + '/' + key)
            query = row.get('query_time')
            query = qualified['query_time'] if query is None else query
            require(observation['query_time'] == qualified['query_time'] == query
                    and flat_times[0] >= row.get('observation', {}).get('start', 0.)
                    and max(flat_times) <= query, 'future frame or shifted query: ' + arm + '/' + key)
            reference = predictions['plain'][key]['observation']
            require(all(observation.get(name) == reference.get(name) for name in shared),
                    'cross-arm RGB/indices/times/native prompt differ: ' + arm + '/' + key)
            require(observation['timestamp_policy'] == 'native-index-fps', 'timestamp policy differs')
            require(all(re.fullmatch(r'[0-9a-f]{64}', observation[name]) for name in
                        ('decoded_rgb_sha256', 'input_ids_sha256')), 'invalid observation hash')
            h, w = qualified['merged_grid']
            expected_tokens = 16 * h * w if arm == 'original_full32' else 14 * 16 + 2 * h * w
            require(result['visual_tokens'] == expected_tokens, 'visual-token budget differs: ' + arm + '/' + key)
            require(result['intervention']['temporal_off'] is False
                    and result['intervention']['block_shuffle_seed'] is None
                    and result['intervention']['block_order'] == list(range(16)), 'unexpected temporal intervention')
            task = task_counts.setdefault(row['task'], {'n': 0, 'correct': 0, 'format_valid': 0})
            task['n'] += 1
            task['correct'] += hit
            task['format_valid'] += formatted
        stats[arm] = {'n': QUESTIONS, 'strict_accuracy': correct / QUESTIONS,
                      'choice_accuracy': choice_correct / QUESTIONS, 'format_valid_fraction': valid / QUESTIONS}
        counts[arm] = {'strict_correct': correct, 'choice_correct': choice_correct,
                       'format_valid': valid, 'format_errors': QUESTIONS - valid,
                       'stored_correct_flag_mismatches': stored_flag_mismatches}
        require(stored_flag_mismatches == 0, 'saved correctness flags disagree with independent parsing: ' + arm)
        arm_report = read(root / 'eval' / 'nextqa' / arm / 'report.json')
        require(arm_report['completed'] is True and arm_report['run'] == runs[arm]['id']
                and arm_report['n'] == QUESTIONS and arm_report['videos'] == SOURCES,
                'incomplete/mismatched arm report: ' + arm)
        published_metric = arm_report['scores']['strict_mc_accuracy']
        close(correct, published_metric['correct'], arm + '/report correct')
        close(QUESTIONS, published_metric['n'], arm + '/report n')
        close(correct / QUESTIONS, published_metric['score'], arm + '/report score')
        for name, value in stats[arm].items():
            close(value, published['scores']['nextqa'][arm][name], arm + '/' + name)
        per_task[arm] = task_counts
        bind(root / 'eval' / 'nextqa' / arm / 'report.json')
    primary = {f't1_minus_{arm}': bootstrap(rows, predictions['t1'], predictions[arm]) for arm in ('plain', 't0')}
    for name, values in primary.items():
        for metric, value in values.items():
            close(value, published['primary_nextqa_strict_paired'][name][metric], name + '/' + metric)
    progression = all(value['delta_pp'] >= 2 and value['ci95_pp'][0] > 0 for value in primary.values())
    close(progression, published['exploratory_progression_criterion_met'], 'primary progression')
    bind(root / 'evaluation_report.json')
    result = {'completed': True, 'audit': 'independent-fixed-final128-nextqa-raw-token-audit-v1',
              'helper_sha256': sha(__file__), 'protocol_sha256': protocol_sha,
              'questions_per_arm': QUESTIONS, 'source_clusters': SOURCES, 'arms': list(ARMS),
              'tokenizer_only': True, 'model_weights_deserialized': False,
              'choice_audit': 'accuracy recomputed from saved option indices; no independent option-logit forward',
              'stats': stats, 'counts': counts, 'primary_nextqa_strict_paired': primary,
              'exploratory_progression_criterion_met': progression, 'comparison_tolerance': TOLERANCE,
              'OVO': {'held': True, 'expected_questions': 674, 'failing_questions': 12,
                      'scored_questions': 0, 'policy': 'no662-row replacement score'},
              'fingerprints': fingerprints,
              'scope': 'one-seed reused public development; no automatic scale-up, continuous-memory '
                       'claim, official OVO/StreamingBench score or new confirmatory endpoint'}
    if descriptive:
        result['descriptive_nextqa_per_task'] = per_task
        result['descriptive_task_scope'] = 'counts only; exploratory description, not a new primary endpoint'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--descriptive-tasks', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    require(str(root).startswith('/data/'), 'this CPU audit executes only on the A100 /data deployment')
    try:
        result = audit(root, args.descriptive_tasks)
    except Exception as exc:
        result = {'completed': False, 'error': repr(exc), 'error_type': type(exc).__name__,
                  'helper_sha256': sha(__file__), 'policy': 'no partial-matrix quality conclusion'}
        write(root / 'final_evaluation_audit.json', result)
        print(json.dumps(result, sort_keys=True), flush=True)
        return 2
    write(root / 'final_evaluation_audit.json', result)
    print(json.dumps({'completed': True, 'receipt': str(root / 'final_evaluation_audit.json'),
                      'questions_per_arm': QUESTIONS, 'source_clusters': SOURCES,
                      'scope': result['scope']}, sort_keys=True), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
