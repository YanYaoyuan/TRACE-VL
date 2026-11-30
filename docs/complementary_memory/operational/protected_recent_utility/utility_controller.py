"""Owned four-A100 frozen-feature extraction, followed by train-only gate fitting."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from trace_vl.core_vlm.prepare import digest
from trace_vl.reservoir_capacity.supervisor import atomic_json, budget, run_jobs

ROOT = Path(__file__).parent
status = {'stage': 'CPU_checks', 'started_unix': time.time(), 'LM_training': False,
          'gate_training': True, 'gpu_ids': [0, 1, 2, 3]}


def ready():
    lines = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                     '--format=csv,noheader,nounits'], text=True, timeout=20)
    free = {int(line.split(',')[0]): int(line.split(',')[1]) for line in lines.splitlines()}
    assert all(free[i] >= 18*1024 for i in range(4)), 'unrelated jobs will not be touched'
    return lines


try:
    env = {**os.environ, 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'HF_HUB_OFFLINE': '1',
           'TRANSFORMERS_OFFLINE': '1', 'PYTHONUNBUFFERED': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
           'TOKENIZERS_PARALLELISM': 'false', 'TRACE_WANDB': '0', 'TRACE_SWANLAB': '0'}
    config = str(ROOT / 'source/pyproject.toml')
    with budget(14400) as deadline:
        atomic_json(ROOT / 'status.json', status)
        tested = [str(ROOT / 'source/tests/test_protected_recent.py'),
                  str(ROOT / 'source/tests/test_native_generate.py'), str(ROOT / 'test_fit_gate.py')]
        run_jobs([('tests', [sys.executable, '-m', 'pytest', '-q', *tested], [])], env,
                 ROOT / 'logs/cpu', min(deadline, time.monotonic()+300), ROOT / 'cpu-jobs.json')
        run_jobs([('lint', ['/data/yyy/TRACE-VL/.venv/bin/ruff', 'check', '--config', config,
                           str(ROOT / 'source/src/trace_vl/core_vlm/protected_recent.py'),
                           str(ROOT / 'source/tests/test_protected_recent.py'),
                           str(ROOT / 'utility_worker.py'), str(ROOT / 'utility_controller.py'),
                           str(ROOT / 'prepare_pilot.py'), str(ROOT / 'fit_gate.py'),
                           str(ROOT / 'test_fit_gate.py')], [])], env,
                 ROOT / 'logs/cpu', min(deadline, time.monotonic()+120), ROOT / 'lint-jobs.json')
        status.update(stage='preparing_training_sources')
        atomic_json(ROOT / 'status.json', status)
        run_jobs([('prepare', [sys.executable, str(ROOT / 'prepare_pilot.py')], [])], env,
                 ROOT / 'logs/prepare', min(deadline, time.monotonic()+600), ROOT / 'prepare-jobs.json')
        inputs = json.loads((ROOT / 'inputs.json').read_text())
        assert inputs['id'] == digest({k: v for k, v in inputs.items() if k != 'id'})
        command = [sys.executable, str(ROOT / 'utility_worker.py'), '--root', str(ROOT)]
        status.update(stage='GPU_smoke', inputs=inputs['id'], gpus_before=ready())
        atomic_json(ROOT / 'status.json', status)
        run_jobs([(f'gpu{i}', [*command, '--slot', str(i), '--smoke'], [i]) for i in range(4)], env,
                 ROOT / 'logs/smoke', min(deadline, time.monotonic()+1800), ROOT / 'smoke-jobs.json')
        smoke = [json.loads(p.read_text()) for p in (ROOT / 'smoke').glob('*.json')]
        assert len(smoke) == 4 and all(x['complete'] and x['parity']['disabled_route_exact']
                                     and x['parity']['dense_repeat_exact'] for x in smoke)
        rate = max(x['seconds'] / x['prefix_steps'] for x in smoke)
        projection = max(sum(inputs['source_steps'][s] for s in shard) for shard in inputs['shards'])
        estimate = rate * projection * 1.25 + 180
        atomic_json(ROOT / 'smoke-ok.json', {'passed': True, 'sources': 4, 'no_quality_scores': True,
                                           'planning_full_seconds': estimate})
        assert estimate <= 10800, 'measured full projection exceeds the bounded pilot budget'
        status.update(stage='full_feature_extraction', planning_full_seconds=estimate,
                      full_started_unix=time.time(), gpus_before=ready())
        atomic_json(ROOT / 'status.json', status)
        run_jobs([(f'gpu{i}', [*command, '--slot', str(i)], [i]) for i in range(4)], env,
                 ROOT / 'logs/full', min(deadline, time.monotonic()+10800), ROOT / 'full-jobs.json')
        status.update(stage='fitting_gate', features=160)
        atomic_json(ROOT / 'status.json', status)
        run_jobs([('fit', [sys.executable, str(ROOT / 'fit_gate.py'), '--root', str(ROOT)], [])], env,
                 ROOT / 'logs/fit', min(deadline, time.monotonic()+300), ROOT / 'fit-jobs.json')
        assert json.loads((ROOT / 'report.json').read_text())['completed']
        status.update(stage='completed', completed_unix=time.time())
except BaseException as exc:
    status.update(stage='held_or_failed', error=f'{type(exc).__name__}: {exc}')
    raise
finally:
    status['updated_unix'] = time.time()
    atomic_json(ROOT / 'status.json', status)
