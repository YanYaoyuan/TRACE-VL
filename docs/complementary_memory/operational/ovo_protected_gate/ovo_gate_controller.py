"""Owned four-A100 frozen gate transfer, with exact baseline reproduction gates."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from trace_vl.core_vlm.data import sha256
from trace_vl.core_vlm.prepare import digest
from trace_vl.reservoir_capacity.supervisor import atomic_json, budget, run_jobs

from ovo_gate_report import report

ROOT = Path(__file__).parent
status = {'stage': 'CPU_checks', 'started_unix': time.time(), 'training': False, 'gpu_ids': [0, 1, 2, 3]}


def ready():
    text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                    '--format=csv,noheader,nounits'], text=True, timeout=20)
    free = {int(line.split(',')[0]): int(line.split(',')[1]) for line in text.splitlines()}
    assert all(free[i] >= 18*1024 for i in range(4)), 'unrelated jobs are not touched'
    return text


try:
    env = {**os.environ, 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'HF_HUB_OFFLINE': '1',
           'TRANSFORMERS_OFFLINE': '1', 'PYTHONUNBUFFERED': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
           'TOKENIZERS_PARALLELISM': 'false', 'TRACE_WANDB': '0', 'TRACE_SWANLAB': '0'}
    with budget(14400) as deadline:
        atomic_json(ROOT / 'status.json', status)
        config = str(ROOT / 'source/pyproject.toml')
        run_jobs([('tests', [sys.executable, '-m', 'pytest', '-q',
                            str(ROOT / 'source/tests/test_protected_gate.py'),
                            str(ROOT / 'source/tests/test_protected_recent.py'),
                            str(ROOT / 'source/tests/test_native_generate.py')], [])], env,
                 ROOT / 'logs/cpu', min(deadline, time.monotonic()+300), ROOT / 'cpu-jobs.json')
        run_jobs([('lint', ['/data/yyy/TRACE-VL/.venv/bin/ruff', 'check', '--config', config,
                           str(ROOT / 'source/src/trace_vl/core_vlm/protected_gate.py'),
                           str(ROOT / 'source/tests/test_protected_gate.py'),
                           str(ROOT / 'ovo_gate_worker.py'), str(ROOT / 'ovo_gate_report.py'),
                           str(ROOT / 'ovo_gate_controller.py')], [])], env,
                 ROOT / 'logs/cpu', min(deadline, time.monotonic()+120), ROOT / 'lint-jobs.json')
        plan = json.loads((ROOT / 'plan.json').read_text())
        code = {str(p.relative_to(ROOT)): sha256(p) for p in (ROOT / 'source/src/trace_vl').rglob('*.py')}
        inputs = {**plan, 'code': {**code, **{n: sha256(ROOT/n) for n in
                  ('ovo_gate_worker.py', 'ovo_gate_report.py', 'ovo_gate_controller.py')}}}
        inputs['id'] = digest(inputs)
        assert not (ROOT / 'inputs.json').exists()
        atomic_json(ROOT / 'inputs.json', inputs)
        command = [sys.executable, str(ROOT / 'ovo_gate_worker.py'), '--root', str(ROOT)]
        status.update(stage='GPU_smoke', inputs=inputs['id'], gpus_before=ready())
        atomic_json(ROOT / 'status.json', status)
        run_jobs([(f'gpu{i}', [*command, '--slot', str(i), '--smoke'], [i]) for i in range(4)], env,
                 ROOT / 'logs/smoke', min(deadline, time.monotonic()+1800), ROOT / 'smoke-jobs.json')
        smoke = report(ROOT, smoke=True)
        assert smoke['passed'] and smoke['planning_full_seconds'] <= 10800
        status.update(stage='full_evaluation', full_started_unix=time.time(),
                      planning_full_seconds=smoke['planning_full_seconds'], gpus_before=ready())
        atomic_json(ROOT / 'status.json', status)
        run_jobs([(f'gpu{i}', [*command, '--slot', str(i)], [i]) for i in range(4)], env,
                 ROOT / 'logs/full', min(deadline, time.monotonic()+10800), ROOT / 'full-jobs.json')
        assert report(ROOT, smoke=False)['completed']
        status.update(stage='completed', completed_unix=time.time())
except BaseException as exc:
    status.update(stage='held_or_failed', error=f'{type(exc).__name__}: {exc}')
    raise
finally:
    status['updated_unix'] = time.time()
    atomic_json(ROOT / 'status.json', status)
