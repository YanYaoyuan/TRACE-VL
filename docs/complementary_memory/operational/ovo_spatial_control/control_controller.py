"""Owned four-GPU spatial-control pipeline; no changes to the completed baseline."""
import os
import subprocess
import sys
import time
from pathlib import Path

from trace_vl.core_vlm.ovo_native_eval import load
from trace_vl.core_vlm.prepare import digest
from trace_vl.reservoir_capacity.supervisor import atomic_json, budget, run_jobs
from trace_vl.v3.run_io import ensure_run_manifest

from control_report import report

ROOT = Path(__file__).parent
status = {'stage': 'CPU_checks', 'started_unix': time.time(), 'training': False, 'gpu_ids': [0, 1, 2, 3]}


def ready():
    text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                    '--format=csv,noheader,nounits'], text=True, timeout=20)
    free = {int(line.split(',')[0]): int(line.split(',')[1]) for line in text.splitlines()}
    assert all(free[i] >= 14*1024 for i in range(4)), 'insufficient free memory; unrelated jobs are untouched'
    return text


try:
    from trace_vl.core_vlm.data import sha256
    plan = __import__('json').loads((ROOT / 'plan.json').read_text())
    env = {**os.environ, 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
           'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONUNBUFFERED': '1',
           'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'TOKENIZERS_PARALLELISM': 'false',
           'TRACE_WANDB': '0', 'TRACE_SWANLAB': '0'}
    os.chdir(ROOT)
    config = str(Path(plan['reference_root']) / 'source/pyproject.toml')
    with budget(10800) as deadline:
        atomic_json(ROOT / 'status.json', status)
        # Safe import/unused-import cleanup occurs before inputs are frozen.
        run_jobs([('format', ['/data/yyy/TRACE-VL/.venv/bin/ruff', 'check', '--fix', '--config', config,
                             str(ROOT / 'control_worker.py'), str(ROOT / 'control_controller.py'),
                             str(ROOT / 'control_report.py'), str(ROOT / 'test_spatial_control.py')], [])],
                 env, ROOT / 'logs/cpu', min(deadline, time.monotonic()+120), ROOT / 'format-jobs.json')
        run_jobs([('tests', [sys.executable, '-m', 'pytest', '-q', str(ROOT / 'test_spatial_control.py')], [])],
                 env, ROOT / 'logs/cpu', min(deadline, time.monotonic()+300), ROOT / 'cpu-jobs.json')
        reference, data = load(Path(plan['reference_root']))
        assert reference['id'] == plan['reference_inputs'] and data['id'] == plan['reference_data_id']
        inputs = {**plan, 'code': {name: sha256(ROOT / name) for name in
                                  ('control_worker.py', 'control_controller.py', 'control_report.py')},
                  'test_sha256': sha256(ROOT / 'test_spatial_control.py')}
        inputs['id'] = digest(inputs)
        ensure_run_manifest(ROOT / 'inputs.json', inputs)
        command = [sys.executable, str(ROOT / 'control_worker.py'), '--root', str(ROOT)]
        status.update(stage='GPU_smoke', inputs=inputs['id'], gpus_before=ready())
        atomic_json(ROOT / 'status.json', status)
        run_jobs([(f'gpu{i}', [*command, '--slot', str(i), '--smoke'], [i]) for i in range(4)],
                 env, ROOT / 'logs/smoke', min(deadline, time.monotonic()+900), ROOT / 'smoke-jobs.json')
        smoke = report(ROOT, smoke=True)
        assert smoke['passed']
        status.update(stage='full_evaluation', full_started_unix=time.time(),
                      planning_full_seconds=smoke['planning_full_seconds'], gpus_before=ready())
        atomic_json(ROOT / 'status.json', status)
        run_jobs([(f'gpu{i}', [*command, '--slot', str(i)], [i]) for i in range(4)],
                 env, ROOT / 'logs/full', min(deadline, time.monotonic()+7200), ROOT / 'full-jobs.json')
        assert report(ROOT, smoke=False)['completed']
        status.update(stage='completed', completed_unix=time.time())
except BaseException as exc:
    status.update(stage='held_or_failed', error=f'{type(exc).__name__}: {exc}')
    raise
finally:
    status['updated_unix'] = time.time()
    atomic_json(ROOT / 'status.json', status)
