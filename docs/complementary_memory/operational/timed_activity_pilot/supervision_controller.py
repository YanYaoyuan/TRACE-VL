"""Autonomous bounded supervision pilot, serialised after the owned role run."""
import copy
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

from trace_vl.core_vlm import endpoint_reader_eval as ev
from trace_vl.reservoir_capacity.supervisor import atomic_json, budget, run_jobs

ROOT = Path(__file__).parent
CONFIG = ev.read(ROOT / 'pilot-inputs.json')
assert CONFIG['id'] == ev.digest({k: v for k, v in CONFIG.items() if k != 'id'})
assert all(ev.sha256(ROOT / name) == value for name, value in CONFIG['operational_code'].items())
DATA = Path(CONFIG['data_root'])
ROLE = Path('/data/yyy/tracevl-runs/reader-role-intervention-3388f63-001')
OLD_TRAIN = Path('/data/yyy/tracevl-runs/frozen-ingest-29cd6af-003/shared')
ORIGINAL = Path('/data/yyy/tracevl-runs/reader-scale1024-data-20261127-001')
state = {'stage': 'concurrent_resource_admission', 'started_unix': time.time(), 'sources': 128,
         'world_size': 4, 'updates': 32, 'training_started': False,
         'training_allocator_fraction': .375, 'co_running_timings_are_not_standalone': True}
lock = (ROOT / '.controller.lock').open('a')
fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def admission(deadline):
    good = 0
    while time.monotonic() < deadline:
        text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                        '--format=csv,noheader,nounits'], text=True, timeout=20)
        free = {int(line.split(',')[0]): int(line.split(',')[1]) for line in text.splitlines()}
        good = good + 1 if all(free[i] >= 19 * 1024 for i in range(4)) else 0
        if good == 3:
            return text
        time.sleep(5)
    raise TimeoutError('GPU admission deadline; unrelated jobs were not stopped')


def command(arm, stop=None):
    native = arm == 'native-reproduction'
    manifest = ORIGINAL / 'native-endpoint-scale.private.jsonl' if native else DATA / 'native-plus-activity.private.jsonl'
    result = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=4',
              str(ROOT / 'bounded_train.py'), '--manifest', str(manifest),
              '--manifest-sha256', CONFIG['native_sha256'] if native else CONFIG['mixed_sha256'],
              '--expected-sources', '1024', '--stage-updates', '32', '--out', str(ROOT / arm)]
    if not native:
        result += ['--supervision-profile', 'timed_activity_aux']
    if stop is not None:
        result += ['--stop-after', str(stop)]
    return result


def check(arm, update):
    path = ROOT / arm
    run = ev.read(path / 'run.json')
    assert run['batch_source_ids'] == CONFIG['batch_source_ids']
    receipt = ev.checked_checkpoint(path / f'checkpoint-{update:06d}', run['id'])
    saved = torch.load(path / f'checkpoint-{update:06d}/training.pt', map_location='cpu', weights_only=True)
    assert len(saved['rng']) == 4 and len(saved['metrics']) == update
    assert all(int(s['step']) == 64 + update for s in saved['optimizer']['state'].values())
    assert all(bool(torch.isfinite(p).all()) for p in saved['parameters'].values())
    audits = [s for metric in saved['metrics'] for s in metric['sources']]
    assert len(audits) == 4 * update and len({s['source_id'] for s in audits}) == 4 * update
    assert all(not s['frozen_ingest'] and not s['prefix_gradients'] and s['stream']['kv_steps'] == 40 for s in audits)
    assert max(s['peak_allocated_gib'] for s in audits) < 26
    assert run['initial_checkpoint']['adapter_sha256'] == 'd60a97dee0a669ae3887da530a581510aef09b24901e11fe2b4d71c48bd0fef4'
    if arm == 'mixed':
        assert run['weak_time_indexed_auxiliary'] and run['visual_grounding_verified'] is False
        assert run['stage_QA'] == CONFIG['mixed_stage_QA']
    return run, receipt, saved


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


def prepare_evaluation(receipt):
    old = Path('/data/yyy/tracevl-runs/frozen-ingest-pair-eval-3388f63-001')
    x = copy.deepcopy(ev.load_inputs(old))
    x.pop('id')
    x.update(protocol='matched-timed-activity-aux-reader-v1',
             checkpoints={'trained_reservoir': {'path': str(ROOT / 'mixed/checkpoint-000032'), 'receipt': receipt}},
             primary='mixed128_minus_native128_300s_reservoir_nll',
             baseline_root=str(old), baseline_variant='shared',
             operational_code=CONFIG['operational_code'], training_config=CONFIG)
    x['id'] = ev.digest(x)
    root = ROOT / 'evaluation'
    root.mkdir(exist_ok=False)
    ev.ensure_run_manifest(root / 'inputs.json', x)
    slots = [{'gpu': i, 'steps': 0, 'tasks': []} for i in range(4)]
    for source in sorted(x['reference']['sources'], key=lambda s: (-max(q['planned_encoder_calls'] for q in s['queries']), s['source_group'])):
        slot = min(slots, key=lambda s: (s['steps'], s['gpu']))
        steps = max(q['planned_encoder_calls'] for q in source['queries'])
        slot['tasks'].append({'source_group': source['source_group'], 'steps': steps})
        slot['steps'] += steps
    atomic_json(root / 'plan.json', {'inputs': x['id'], 'slots': slots, 'partial_quality_used': False})
    return root


try:
    os.chdir(ROOT / 'source')
    env = {**os.environ, 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'TOKENIZERS_PARALLELISM': 'false',
           'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}
    with budget(46800) as deadline:
        atomic_json(ROOT / 'status.json', state)
        role = ev.read(ROLE / 'status.json')
        assert role['stage'] in ('full_cross_role_evaluation', 'completed'), 'Inspect unexpected role-run status'
        state['other_owned_run_at_admission'] = role['stage']
        state.update(stage='native_update_reproduction', gpu_snapshot=admission(min(deadline, time.monotonic() + 1800)))
        atomic_json(ROOT / 'status.json', state)
        run_jobs([('native-reproduction', command('native-reproduction', 1), [0, 1, 2, 3])], env,
                 ROOT / 'logs/native', min(deadline, time.monotonic() + 1800), ROOT / 'native-jobs.json')
        _, native_receipt, replay = check('native-reproduction', 1)
        expected = torch.load(OLD_TRAIN / 'checkpoint-000001/training.pt', map_location='cpu', weights_only=True)
        for field in ('parameters', 'optimizer', 'rng'):
            equal(replay[field], expected[field])
        assert native_receipt['adapter_sha256'] == '252d4b4082a55e7d1d98b879944f667f86316a9aa5ab0a4bc533899f252bf2f4'
        atomic_json(ROOT / 'native-reproduction.json', {'passed': True, 'parameters_Adam_RNG_exact': True,
                                                       'checkpoint': native_receipt})
        state.update(stage='mixed_first_update', training_started=True)
        atomic_json(ROOT / 'status.json', state)
        run_jobs([('mixed-first', command('mixed', 1), [0, 1, 2, 3])], env,
                 ROOT / 'logs/first', min(deadline, time.monotonic() + 1800), ROOT / 'first-jobs.json')
        _, first, _ = check('mixed', 1)
        assert first['adapter_sha256'] != 'd60a97dee0a669ae3887da530a581510aef09b24901e11fe2b4d71c48bd0fef4'
        state['stage'] = 'mixed_training_after_fresh_process_restore'
        atomic_json(ROOT / 'status.json', state)
        run_jobs([('mixed-full', command('mixed'), [0, 1, 2, 3])], env,
                 ROOT / 'logs/train', min(deadline, time.monotonic() + 7200), ROOT / 'train-jobs.json')
        run, receipt, _ = check('mixed', 32)
        assert ev.read(ROOT / 'mixed/report.json')['completed']
        atomic_json(ROOT / 'training-verification.json', {'passed': True, 'run': run['id'], 'checkpoint': receipt,
                                                         'sources': 128, 'Adam_step': 96, 'QA': run['stage_QA']})
        evaluation = prepare_evaluation(receipt)
        state.update(stage='complete_development_evaluation', evaluation_root=str(evaluation),
                     gpu_snapshot=admission(min(deadline, time.monotonic() + 1800)))
        atomic_json(ROOT / 'status.json', state)
        run_jobs([(f'eval-{i}', [sys.executable, str(ROOT / 'supervision_eval_worker.py'), '--root', str(evaluation),
                                 '--slot', str(i)], [i]) for i in range(4)], env, ROOT / 'logs/eval',
                 min(deadline, time.monotonic() + 10800), ROOT / 'evaluation-jobs.json')
        from supervision_report import report
        assert report(evaluation)['completed']
        state['stage'] = 'completed'
except BaseException as exc:
    state.update(stage='held_or_failed', error=type(exc).__name__ + ': ' + str(exc))
    raise
finally:
    state['updated_unix'] = time.time()
    atomic_json(ROOT / 'status.json', state)
