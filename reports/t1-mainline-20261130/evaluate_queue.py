"""A100-only fixed-final-checkpoint development evaluation; deploy/start separately."""
from __future__ import annotations

import concurrent.futures
import fcntl
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'source'
PYTHON = '/data/yyy/TRACE-VL/.venv/bin/python'
MODEL = '/data/yyy/tracevl-data/core-pool-probe-2efc7cc/model'
DEV = Path('/nas-data/vlm/yyy/tracevl-data/core-transfer-v1-f1c19a7')
TRAINED = {'t1': 'causal-memory', 'plain': 'none', 't0': 'causal'}
ARMS = (*TRAINED, 'original_mixed', 'original_full32')
EXPECTED = {
    'ovo': (674, '5f196abfa6f1515f16924f96ce63434fca98009886bce63e25b60099a5ac6c54'),
    'nextqa': (1744, '6acb39f456bec3513b4b61d6d073f2f0f12de8056b86cf6b6b400a16a55f17ac'),
}
ENV = {**os.environ, 'PYTHONPATH': str(SOURCE / 'src'), 'HF_HUB_OFFLINE': '1',
       'TRANSFORMERS_OFFLINE': '1', 'TRACE_WANDB': '0', 'TRACE_SWANLAB': '0',
       'WANDB_MODE': 'offline', 'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': '4',
       'MKL_NUM_THREADS': '4', 'TOKENIZERS_PARALLELISM': 'false',
       'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def write(path, value, *, immutable=False):
    raw = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if immutable and path.exists():
        if path.read_text() != raw:
            raise ValueError(f'frozen evaluation identity differs: {path}')
        return
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(raw)
    os.replace(temporary, path)


def status(stage, **values):
    value = {'stage': stage, 'observed_unix': time.time(), **values}
    write(ROOT / 'evaluation_status.json', value)
    print(json.dumps(value), flush=True)


def freeze_protocol():
    protocol = json.loads((ROOT / 'eval_protocol.json').read_text())
    for name, (count, checksum) in EXPECTED.items():
        if protocol['benchmarks'][name] != {'questions': count, 'sha256': checksum}:
            raise ValueError('root-frozen population differs from this implementation')
    if (protocol['generation']['max_new_tokens'] != 8 or protocol['interval']['samples'] != 4000
            or protocol['interval']['seed'] != 23 or protocol['interval']['confidence'] != .95
            or protocol['interval']['resampling_unit'] != 'source-video'):
        raise ValueError('root-frozen decoding/interval differs from this implementation')
    code = {str(p.relative_to(SOURCE)): sha(p)
            for directory in (SOURCE / 'src/trace_vl/core_vlm', SOURCE / 'src/trace_vl/v3')
            for p in sorted(directory.glob('*.py'))}
    if not code or 'src/trace_vl/core_vlm/causal_memory.py' not in code:
        raise ValueError('pinned T1 source bundle is missing')
    runtime = {
        'root_protocol_sha256': sha(ROOT / 'eval_protocol.json'),
        'protocol': protocol['protocol'], 'source': str(SOURCE), 'source_code': code,
        'queue_sha256': sha(__file__), 'model': MODEL, 'trained_arms': TRAINED,
        'arms': list(ARMS), 'fixed_checkpoint_update': 128, 'checkpoint_selection': 'none; final128 only',
        'manifests': {name: {'path': str(DEV / f'{name}.jsonl'), 'questions': n, 'sha256': digest}
                      for name, (n, digest) in EXPECTED.items()},
        'observation': {'steps': 16, 'actual_distinct_frames': 32, 'pixels': 65536,
                        'historical_pool_grid': [4, 4], 'recent_dense_steps': 2,
                        'sampling': 'uniform-frame-index-within-causal-observation',
                        'timestamp_policy': 'native-index-fps', 'fresh_lm_per_question': True},
        'generation': {'raw_full_vocabulary_greedy': True, 'max_new_tokens': 8,
                       'eos': 'tokenizer.eos_token_id; existing core_vlm.evaluate protocol',
                       'prompt': 'existing internal core MC template; thinking disabled',
                       'choice_logits': 'auxiliary --mc-choice-score; does not constrain generated text'},
        'primary': {'dataset': 'nextqa', 'metric': 'strict raw-greedy accuracy via control.score_answer',
                    'contrasts': ['t1_minus_plain', 't1_minus_t0'],
                    'interval': '95% source-group/video cluster bootstrap, 4000 draws, seed23',
                    'exploratory_progression': 'both point gains >=2pp and both CI lower bounds >0',
                    'automatic_scale_up': False},
        'secondary': 'OVO BT and RT available-task strict macros; task coverage explicit; no overall score',
        'original_reference': 'original_mixed uses matched token budget; original_full32 uses the same '
                              '32 observed frames at full density and is an extra-budget reference',
        'qualification': 'all existing rows in each frozen cohort must have32 usable actual causal frames and fit4x4; '
                         'hold that entire cohort on any failure or known training alias/exact-byte overlap; '
                         'other complete clean cohorts may proceed without row drops; '
                         'never drop rows, move query times, repeat frames or select using model scores',
        'scope': '1744 NExT-QA official-validation subset and674 reused OVO diagnostic questions; '
                 'custom bounded32-frame development, one training seed. Not full official OVO, '
                 'FAR, StreamingBench, continuous-stream memory or a confirmatory paper result.',
    }
    write(ROOT / 'evaluation_runtime.json', runtime, immutable=True)
    return protocol


def wait_training_identity():
    """Start CPU qualification once T1 publishes its complete TRAIN identity."""
    path = ROOT / 'train/t1/run.json'
    deadline = time.monotonic() + 24 * 3600
    while not path.is_file():
        if time.monotonic() > deadline:
            raise TimeoutError('T1 has not published its training identity')
        status('waiting-for-train-identity-before-parallel-cpu-qualification')
        time.sleep(30)
    return json.loads(path.read_text())


def wait_checkpoints(protocol):
    from trace_vl.core_vlm.train import checked_checkpoint

    deadline = time.monotonic() + 24 * 3600
    last = 0.
    while True:
        missing = [arm for arm in TRAINED
                   if not (ROOT / 'train' / arm / 'checkpoint-000128/complete.json').is_file()]
        if not missing:
            break
        if time.monotonic() > deadline:
            raise TimeoutError('final128 checkpoints incomplete: ' + ','.join(missing))
        if time.monotonic() - last > 30:
            status('waiting-for-all-fixed-final128-checkpoints', missing=missing)
            last = time.monotonic()
        time.sleep(5)
    runs, receipts = {}, {}
    for arm, kind in TRAINED.items():
        folder = ROOT / 'train' / arm
        run = json.loads((folder / 'run.json').read_text())
        cfg = run['config']
        if (cfg.get('temporal', 'none') != kind or cfg['steps'] != 16 or cfg['pixels'] != 65536
                or cfg['mode'] != 'grid' or cfg['pool_grid'] != [4, 4]
                or cfg.get('recent_dense_steps', 0) != 2 or cfg['updates'] != 128):
            raise ValueError(f'not the fixed T1 pilot configuration: {arm}')
        for name, digest in run['code'].items():
            path = SOURCE / 'src/trace_vl/core_vlm' / name
            if sha(path) != digest:
                raise ValueError(f'pinned pilot source changed: {arm}/{name}')
        receipts[arm] = checked_checkpoint(folder / 'checkpoint-000128', run['id'])
        if receipts[arm]['update'] != 128:
            raise ValueError('checkpoint is not final128')
        runs[arm] = run
    for key in ('model', 'manifest_sha256', 'ids', 'videos', 'world_size', 'objective'):
        if any(run[key] != runs['plain'][key] for run in runs.values()):
            raise ValueError('training population/identity is unmatched: ' + key)
    if runs['plain']['world_size'] != 4:
        raise ValueError('pilot was not four-rank training')
    configs = [{k: v for k, v in run['config'].items() if k != 'temporal'} for run in runs.values()]
    if any(value != configs[0] for value in configs[1:]) or any(
            run['initial_checkpoint'] is not None for run in runs.values()):
        raise ValueError('training recipes or fresh-base initialization differ')
    initial = [json.loads((ROOT / 'train' / arm / 'initialization.json').read_text())['lora_sha256']
               for arm in TRAINED]
    if len(set(initial)) != 1:
        raise ValueError('initial LM LoRA tensors differ')
    schedules = []
    for arm in TRAINED:
        entries = [json.loads(line) for line in (ROOT / 'train' / arm / 'metrics.jsonl').read_text().splitlines()]
        if [entry['update'] for entry in entries] != list(range(1, 129)):
            raise ValueError('actual pilot update coverage differs')
        schedules.append([[entry[key] for key in ('question_ids_by_rank', 'lr', 'answer_tokens',
                           'visual_tokens', 'dense_visual_tokens', 'historical_visual_tokens')]
                          for entry in entries])
    if any(value != schedules[0] for value in schedules[1:]):
        raise ValueError('realized training samples/LR/token budgets differ')
    write(ROOT / 'evaluation_checkpoints.json', receipts, immutable=True)
    return runs, receipts


def qualify(runs):
    import numpy as np
    from trace_vl.core_vlm.data import presentation_frames, probe_video, read_split
    from trace_vl.core_vlm.prepare import aliases
    from trace_vl.v3.backbone import frame_size

    trained = runs['plain']
    train_path = Path(trained['config']['manifest'])
    if sha(train_path) != trained['manifest_sha256']:
        raise ValueError('current TRAIN manifest differs from committed training identity')
    train_rows = read_split(train_path, 'train')
    if {r['id'] for r in train_rows} != set(trained['ids']):
        raise ValueError('current TRAIN rows differ from trained population')
    def declared_aliases(row):
        values = list(row.get('source_aliases', []))
        values += [row.get(key) for key in ('source_group', 'source_id', 'upstream_id',
                                           'original_video', 'relative_video', 'video')]
        result = set()
        for value in values:
            if value is None:
                continue
            value = str(value)
            for prefix in ('source:', 'ovo:', 'nextqa:'):
                if value.startswith(prefix):
                    value = value.removeprefix(prefix)
                    break
            result.update(aliases(value))
        return result

    blocked_aliases = set().union(*(declared_aliases(row) for row in train_rows))
    train_hashes = set(trained['videos'].values())
    datasets, manifest_errors, actual_counts = {}, {}, {}
    for name, (count, digest) in EXPECTED.items():
        path = DEV / f'{name}.jsonl'
        try:
            actual_counts[name] = sum(bool(line.strip()) for line in path.read_text().splitlines())
            if sha(path) != digest:
                raise ValueError(f'published development manifest changed: {name}')
            rows = read_split(path, 'val')
            if len(rows) != count:
                raise ValueError(f'published development count differs: {name}/{len(rows)}')
            datasets[name] = rows
        except Exception as exc:
            manifest_errors[name] = repr(exc)
    paths = sorted({r['video'] for rows in datasets.values() for r in rows})
    sources, errors = {}, {}

    def probe(path):
        before = Path(path).stat()
        metadata = probe_video(Path(path), timeout=600)
        pts, keep = presentation_frames(metadata['frames'], drop_bad_pts=False)
        stream = metadata['streams'][0]
        h, w = frame_size(stream['height'], stream['width'], 65536, 32)
        fps = float(Fraction(stream.get('avg_frame_rate', '0/1')))
        checksum = sha(path)
        after = Path(path).stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError('media changed during qualification')
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('native processor requires measured positive FPS')
        return {'times': pts - pts[0], 'keep': keep, 'sha256': checksum,
                'merged_grid': [h // 32, w // 32], 'source_fps': fps,
                'bytes': before.st_size, 'mtime_ns': before.st_mtime_ns}

    status('qualifying-all-existing-development-questions', videos=len(paths), required_frames=32)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        tasks = {pool.submit(probe, path): path for path in paths}
        for done, future in enumerate(concurrent.futures.as_completed(tasks), 1):
            path = tasks[future]
            try:
                sources[path] = future.result()
            except Exception as exc:
                errors[path] = repr(exc)
            if done % 20 == 0:
                status('qualifying-development-media', checked=done, total=len(paths), errors=len(errors))
    failures, overlaps, observations = [], [], {}
    for dataset, rows in datasets.items():
        for row in rows:
            key, video = row['id'], row['video']
            info = sources.get(video)
            if info is None:
                failures.append({'dataset': dataset, 'id': key, 'video': video,
                                 'reason': 'unresolved_media_probe', 'error': errors[video]})
                continue
            known = declared_aliases(row)
            shared = sorted(known & blocked_aliases)
            exact = info['sha256'] in train_hashes
            if shared or exact:
                overlaps.append({'dataset': dataset, 'id': key, 'video': video,
                                 'shared_aliases': shared, 'exact_training_bytes': exact})
            try:
                times, keep = info['times'], info['keep']
                observation = row.get('observation', {})
                start = float(observation.get('start', 0.))
                end = observation.get('end', 'video_end')
                end = float(times[np.flatnonzero(keep)[-1]]) if end == 'video_end' else float(end)
                query = row.get('query_time')
                if query is None:
                    if row.get('protocol') != 'offline':
                        raise ValueError('online examples require query_time')
                    query = end
                query = float(query)
                if not all(math.isfinite(v) for v in (start, end, query)) or not 0 <= start <= end or query < start:
                    raise ValueError('invalid observation/query bounds')
                indices = np.flatnonzero(keep & (times >= start) & (times <= min(end, query)))
                count = len(indices)
                observed = {'dataset': dataset, 'id': key, 'video': video, 'query_time': query,
                            'actual_causal_frames_available': count, 'required_frames': 32,
                            'merged_grid': info['merged_grid'], 'media_sha256': info['sha256']}
                observations[key] = observed
                if count < 32 or min(info['merged_grid']) < 4:
                    failures.append({**observed, 'reason': 'insufficient_distinct_causal_frames' if count < 32
                                     else 'spatial_grid_below4x4'})
                else:
                    chosen = indices[np.linspace(0, count - 1, 32).round().astype(int)]
                    if len(np.unique(chosen)) != 32:
                        raise ValueError('uniform selection is not32 distinct frames')
                    observed['frame_indices'] = chosen.tolist()
                    observed['frame_times'] = times[chosen].tolist()
            except Exception as exc:
                failures.append({'dataset': dataset, 'id': key, 'video': video,
                                 'reason': 'observation_validation_failed', 'error': repr(exc)})
    report = {'complete': not failures and not overlaps and not errors and not manifest_errors,
              'questions': actual_counts, 'videos': len(paths), 'manifest_errors': manifest_errors,
              'qualified_questions': {name: sum(r['id'] in observations and
                  observations[r['id']]['actual_causal_frames_available'] >= 32 and
                  min(observations[r['id']]['merged_grid']) >= 4 for r in rows)
                  for name, rows in datasets.items()},
              'failure_count': len(failures), 'overlap_question_count': len(overlaps),
              'failures': failures, 'known_training_overlaps': overlaps, 'media_errors': errors,
              'media': {path: {key: info[key] for key in ('sha256', 'bytes', 'mtime_ns')}
                        for path, info in sources.items()},
              'observations': observations, 'training_manifest_sha256': trained['manifest_sha256'],
              'scope': 'all existing questions retained; no score-based filtering. Known aliases/exact '
                       'bytes only; unknown reencodings and pretraining contamination are uncertified.'}
    report['cohorts'] = {name: {
        'expected_questions': EXPECTED[name][0], 'actual_questions': actual_counts.get(name),
        'manifest_error': manifest_errors.get(name),
        'qualified': name in datasets and not any(item['dataset'] == name for item in [*failures, *overlaps]),
        'failure_count': sum(item['dataset'] == name for item in failures),
        'overlap_question_count': sum(item['dataset'] == name for item in overlaps),
    } for name in EXPECTED}
    write(ROOT / 'evaluation_qualification.json', report)
    if not report['complete']:
        status('cohort-qualification-holds', failure_count=len(failures),
               overlap_question_count=len(overlaps), qualified_questions=report['qualified_questions'],
               cohorts=report['cohorts'],
               inventory=str(ROOT / 'evaluation_qualification.json'))
    return {name: rows for name, rows in datasets.items() if report['cohorts'][name]['qualified']}


def jobs(name, commands, devices, timeout=24 * 3600):
    active = []
    logs = ROOT / 'evaluation_logs'
    logs.mkdir(exist_ok=True)
    begin = time.monotonic()
    try:
        for index, (command, cuda) in enumerate(zip(commands, devices, strict=True)):
            handle = (logs / f'{name}-{index}.log').open('ab', buffering=0)
            process = subprocess.Popen(command, cwd=SOURCE, env={**ENV, 'CUDA_VISIBLE_DEVICES': cuda},
                                       stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            active.append((process, handle))
        status('running-fixed-development-evaluation', job=name, pids=[p.pid for p, _ in active])
        while any(p.poll() is None for p, _ in active):
            failed = [p.returncode for p, _ in active if p.poll() is not None and p.returncode]
            if failed:
                raise RuntimeError(f'{name} failed exits{failed}; inspect {logs}')
            if time.monotonic() - begin > timeout:
                raise TimeoutError(name)
            time.sleep(2)
        if any(p.returncode for p, _ in active):
            raise RuntimeError(f'{name} failed; inspect {logs}')
        seconds = time.monotonic() - begin
        gpu_workers = sum(bool(cuda) for cuda in devices)
        with (ROOT / 'evaluation_costs.jsonl').open('a') as handle:
            handle.write(json.dumps({'job': name, 'wall_seconds': seconds,
                'gpu_workers': gpu_workers, 'allocated_gpu_hours': seconds * gpu_workers / 3600,
                'scope': 'whole-process wall time including hashing/loading; not kernel/deployment throughput'}) + '\n')
    finally:
        for process, _ in active:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process, handle in active:
            if process.poll() is None:
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            handle.close()


def evaluate_dataset(dataset, rows):
    qualification = json.loads((ROOT / 'evaluation_qualification.json').read_text())
    for path in {row['video'] for row in rows}:
        expected = qualification['media'][path]
        actual = Path(path).stat()
        if (actual.st_size, actual.st_mtime_ns) != (expected['bytes'], expected['mtime_ns']):
            raise ValueError('development media changed after pre-scoring qualification: ' + path)
    for arm in ARMS:
        full = arm == 'original_full32'
        command = [PYTHON, '-m', 'trace_vl.core_vlm.evaluate', '--model', MODEL,
                   '--manifest', str(DEV / f'{dataset}.jsonl'), '--out', str(ROOT / 'eval' / dataset / arm),
                   '--steps', '16', '--pixels', '65536', '--pool-grid', '4', '4',
                   '--mode', 'full' if full else 'grid', '--recent-dense-steps', '0' if full else '2',
                   '--timestamp-policy', 'native-index-fps', '--split', 'val', '--limit', '0',
                   '--max-new-tokens', '8', '--mc-choice-score', '--shards', '4']
        if arm in TRAINED:
            command += ['--checkpoint', str(ROOT / 'train' / arm / 'checkpoint-000128')]
        gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                       '--format=csv,noheader,nounits'], text=True)
        free = {int(line.split(',')[0]): int(line.split(',')[1]) for line in gpu.splitlines()}
        if any(free.get(i, 0) < 24 * 1024 for i in range(4)):
            raise RuntimeError('evaluation GPUs occupied; no unrelated jobs interrupted')
        jobs(f'{dataset}-{arm}', [[*command, '--shard', str(i), '--device', 'cuda:0']
                                 for i in range(4)], [str(i) for i in range(4)])
        jobs(f'{dataset}-{arm}-report', [[*command, '--report-only']], [''], timeout=600)


def evaluate_all(datasets):
    from trace_vl.core_vlm.transfer import audit_observations, collect

    qualification = json.loads((ROOT / 'evaluation_qualification.json').read_text())
    complete, holds = {}, {}
    for name, rows in datasets.items():
        try:
            evaluate_dataset(name, rows)
            predictions = {arm: collect(rows, ROOT / 'eval' / name / arm) for arm in ARMS}
            audit_observations(rows, predictions)
            for row in rows:
                expected_media = qualification['observations'][row['id']]['media_sha256']
                if any(values[row['id']]['observation']['video_sha256'] != expected_media
                       for values in predictions.values()):
                    raise ValueError('inference media differs from nonoverlap qualification')
                budgets = [predictions[arm][row['id']]['visual_tokens']
                           for arm in (*TRAINED, 'original_mixed')]
                if len(set(budgets)) != 1 or any(type(n) is not int or n <= 0 for n in budgets):
                    raise ValueError('mixed-layout token budgets differ')
            complete[name] = rows
        except Exception as exc:
            holds[name] = {'stage': 'inference/report-only', 'error': repr(exc),
                           'questions_retained': len(rows), 'partial_results_not_scored': True}
            status('held-one-development-cohort', dataset=name, details=holds[name])
    write(ROOT / 'evaluation_scoring_holds.json', holds)
    return complete, holds


def report(datasets, scoring_holds):
    from trace_vl.core_vlm.control import score_answer
    from trace_vl.core_vlm.experiment import paired
    from trace_vl.core_vlm.score_ovo import BACKWARD, REALTIME
    from trace_vl.core_vlm.transfer import audit_observations, collect, stats

    maps, scores = {}, {}
    qualification = json.loads((ROOT / 'evaluation_qualification.json').read_text())
    for dataset, rows in datasets.items():
        maps[dataset] = {arm: collect(rows, ROOT / 'eval' / dataset / arm) for arm in ARMS}
        audit_observations(rows, maps[dataset])
        scores[dataset] = {arm: stats(rows, predictions) for arm, predictions in maps[dataset].items()}
        for row in rows:
            expected_media = qualification['observations'][row['id']]['media_sha256']
            if any(values[row['id']]['observation']['video_sha256'] != expected_media
                   for values in maps[dataset].values()):
                raise ValueError('inference media differs from nonoverlap qualification')
            budgets = [maps[dataset][arm][row['id']]['visual_tokens']
                       for arm in (*TRAINED, 'original_mixed')]
            if len(set(budgets)) != 1 or any(type(n) is not int or n <= 0 for n in budgets):
                raise ValueError('mixed-layout token budgets differ')
    primary = {f't1_minus_{reference}': paired(datasets['nextqa'], maps['nextqa']['t1'], maps['nextqa'][reference],
                                              seed=23, samples=4000)
               for reference in ('plain', 't0')} if 'nextqa' in datasets else None
    if primary:
        for value in primary.values():
            if value:
                value['unit'] = 'source_group when supplied, otherwise video'
    criterion = (all(value and value['ci95_pp'] and value['delta_pp'] >= 2 and value['ci95_pp'][0] > 0
                     for value in primary.values()) if primary else None)
    ovo = {}
    for arm in ARMS if 'ovo' in datasets else ():
        values = maps['ovo'][arm]
        per_task = {}
        for task in sorted({r['task'] for r in datasets['ovo']}):
            selected = [r for r in datasets['ovo'] if r['task'] == task]
            per_task[task] = {'n': len(selected), 'strict_percent': 100 * sum(
                score_answer(values[r['id']]['answer'], r)['correct'] for r in selected) / len(selected)}
        macros = {}
        for name, tasks in (('backward', BACKWARD), ('realtime', REALTIME)):
            available = [t for t in tasks if t in per_task]
            macros[name] = {'available_tasks': available, 'missing_tasks': [t for t in tasks if t not in per_task],
                            'strict_task_macro_percent': sum(per_task[t]['strict_percent'] for t in available)
                            / len(available) if available else None}
        ovo[arm] = {'per_task': per_task, 'category_macros': macros, 'official_overall': None}
    held = {name: details for name, details in qualification['cohorts'].items() if not details['qualified']}
    held.update(scoring_holds)
    result = {'completed': not held, 'qualified_cohorts_completed': True,
              'evaluated_datasets': list(datasets), 'held_populations': held,
              'protocol_sha256': sha(ROOT / 'eval_protocol.json'),
              'fixed_checkpoint_update': 128, 'scores': scores, 'primary_nextqa_strict_paired': primary,
              'primary_decision_available': primary is not None,
              'primary_unavailable_reason': None if primary is not None else 'entire frozen NExTQA cohort held',
              'exploratory_progression_criterion_met': criterion, 'automatic_scale_up': False,
              'secondary_ovo_strict': ovo, 'matched_token_arms': [*TRAINED, 'original_mixed'],
              'costs': [json.loads(line) for line in (ROOT / 'evaluation_costs.jsonl').read_text().splitlines()]
                       if (ROOT / 'evaluation_costs.jsonl').is_file() else [],
              'extra_budget_reference': 'original_full32',
              'scope': 'one seed; repeatedly used development subsets; raw greedy primary and option-logit '
                       'diagnostic co-reported. Not official OVO/FAR/StreamingBench, a new scientific claim, '
                       'or proof of continuous streaming memory.'}
    write(ROOT / 'evaluation_report.json', result)
    status('completed-qualified-cohorts-with-holds' if held else 'completed-fixed-development-evaluation',
           report=str(ROOT / 'evaluation_report.json'), held_populations=held,
           exploratory_progression_criterion_met=criterion, automatic_scale_up=False)


def main():
    if not str(ROOT).startswith('/data/'):
        raise RuntimeError('this queue is authored locally but must execute only on the A100 /data deployment')
    with (ROOT / '.evaluation-queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.path.insert(0, str(SOURCE / 'src'))
        protocol = freeze_protocol()
        early_training = wait_training_identity()
        datasets = qualify({'plain': early_training})
        if not datasets:
            status('held-all-development-cohorts-before-scoring',
                   inventory=str(ROOT / 'evaluation_qualification.json'), primary_decision_available=False)
            return
        runs, _ = wait_checkpoints(protocol)
        for key in ('model', 'manifest_sha256', 'ids', 'videos'):
            if early_training[key] != runs['plain'][key]:
                raise ValueError('qualified and final TRAIN identities differ: ' + key)
        write(ROOT / 'evaluation_inputs.json', {
            'protocol_sha256': sha(ROOT / 'eval_protocol.json'),
            'runtime_sha256': sha(ROOT / 'evaluation_runtime.json'),
            'qualification_sha256': sha(ROOT / 'evaluation_qualification.json'),
            'checkpoints_sha256': sha(ROOT / 'evaluation_checkpoints.json'),
        }, immutable=True)
        completed, scoring_holds = evaluate_all(datasets)
        report(completed, scoring_holds)


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        if str(ROOT).startswith('/data/'):
            previous = json.loads((ROOT / 'evaluation_status.json').read_text()) if (
                ROOT / 'evaluation_status.json').exists() else {}
            status('held-or-failed', error=repr(exc), previous_stage=previous.get('stage'),
                   detail_inventory=str(ROOT / 'evaluation_qualification.json'))
        raise
