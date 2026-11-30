"""Bounded A100 controller: CPU checks, immutable data, smoke, full evaluation."""
import os
import subprocess
import sys
import time
from pathlib import Path

from trace_vl.core_vlm.control import checkpoint_identity
from trace_vl.complementary_memory.native_state import versions
from trace_vl.core_vlm.official_ovo import UPSTREAM_BLOBS, OVOMCProtocol
from trace_vl.core_vlm.ovo_native_eval import code_identity, read
from trace_vl.core_vlm.prepare import digest
from trace_vl.reservoir_capacity.supervisor import atomic_json, budget, run_jobs
from trace_vl.v3.run_io import ensure_run_manifest

from native_report import report

ROOT = Path(__file__).parent
status = {'stage': 'CPU_checks', 'started_unix': time.time(), 'gpu_ids': [0, 1, 2, 3],
          'training': False, 'scope': 'OVO nine-task development subset, generative baselines, no official overall'}


def available():
    text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                    '--format=csv,noheader,nounits'], text=True, timeout=20)
    values = {int(l.split(',')[0]): int(l.split(',')[1]) for l in text.splitlines()}
    assert all(values[i] >= 24 * 1024 for i in range(4)), 'insufficient free GPU memory; hold, do not stop other jobs'
    return text


try:
    os.chdir(ROOT / 'source')
    env = {**os.environ, 'PYTHONPATH': str(ROOT / 'source/src'), 'PYTHONUNBUFFERED': '1',
           'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'TRACE_OVO_UPSTREAM': str(ROOT / 'upstream'),
           'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
           'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'TRACE_WANDB': '0', 'TRACE_SWANLAB': '0'}
    with budget(54000) as deadline:
        atomic_json(ROOT / 'runtime-status.json', status)
        run_jobs([('tests', [sys.executable, '-m', 'pytest', '-q', 'tests/test_native_generate.py',
                            'tests/test_official_ovo.py', 'tests/test_core_vlm_native.py',
                            'tests/test_complementary_state.py', 'tests/test_ovo_native_eval.py'], []),
                  ('lint', ['/data/yyy/TRACE-VL/.venv/bin/ruff', 'check',
                            'src/trace_vl/core_vlm/native_generate.py', 'src/trace_vl/core_vlm/official_ovo.py',
                            'src/trace_vl/core_vlm/ovo_native_eval.py', 'tests/test_native_generate.py',
                            'tests/test_ovo_native_eval.py'], [])],
                 env, ROOT / 'logs/cpu', min(deadline, time.monotonic() + 600), ROOT / 'cpu-jobs.json')
        status['stage'] = 'waiting_for_prepared_data'
        atomic_json(ROOT / 'runtime-status.json', status)
        wait_end = time.monotonic() + 5400
        while True:
            prepared = read(ROOT / 'prepare-jobs.json')
            assert prepared['status'] != 'held_or_failed', 'data preparation failed'
            if prepared['status'] == 'completed':
                break
            assert time.monotonic() < min(wait_end, deadline), 'data preparation deadline'
            time.sleep(2)
        data = read(ROOT / 'data.json')
        assert data['id'] == digest({k: v for k, v in data.items() if k != 'id'})
        assert checkpoint_identity(data['model']) == data['model_identity']
        OVOMCProtocol(ROOT / 'upstream')
        from trace_vl.core_vlm.data import sha256
        inputs = {'protocol': 'ovo-causal-native-generative-development-v1', 'data_id': data['id'],
                  'data_sha256': sha256(ROOT / 'data.json'), 'code': code_identity(),
                  'operational_code': {n: sha256(ROOT / n) for n in
                                       ('runtime_controller.py', 'native_report.py', 'prepare_data.py')},
                  'upstream_blobs': UPSTREAM_BLOBS, 'variants': ['original', 'plain', 'reservoir64'],
                  'versions': versions(),
                  'policies': ['reservoir40', 'recent8', 'native_recent2', 'text_only'],
                  'generation': {'algorithm': 'raw full-vocabulary greedy', 'max_new_tokens': 16,
                      'eos': 'pinned model generation_config', 'thinking': False, 'logit_processors': False,
                      'constrained_option_decoding': False}, 'pixels': 65536, 'fps': 2,
                  'pool_grid': [4, 4], 'recent': 8, 'historical': 32, 'memory_seed': 17,
                  'native_recent2': 'fresh state, last two dense two-frame blocks; record actual tokens',
                  'timestamp_policy': 'native index/FPS text; actual PTS determines causal observations',
                  'scope': data['scope'], 'shards': 4, 'official_overall': None}
        inputs['id'] = digest(inputs)
        ensure_run_manifest(ROOT / 'inputs.json', inputs)
        command = [sys.executable, '-m', 'trace_vl.core_vlm.ovo_native_eval', '--root', str(ROOT)]
        status.update(stage='GPU_smoke', inputs=inputs['id'], gpus_before=available())
        atomic_json(ROOT / 'runtime-status.json', status)
        atomic_json(ROOT / 'status.json', status)
        run_jobs([(f'gpu{i}', [*command, '--slot', str(i), '--smoke'], [i]) for i in range(4)],
                 env, ROOT / 'logs/smoke', min(deadline, time.monotonic() + 3600), ROOT / 'smoke-jobs.json')
        smoke = report(ROOT, smoke=True)
        assert smoke['passed']
        status.update(stage='full_evaluation', full_started_unix=time.time(),
                      planning_full_seconds=smoke['planning_full_seconds'], gpus_before=available())
        atomic_json(ROOT / 'runtime-status.json', status)
        atomic_json(ROOT / 'status.json', status)
        run_jobs([(f'gpu{i}', [*command, '--slot', str(i)], [i]) for i in range(4)],
                 env, ROOT / 'logs/full', min(deadline, time.monotonic() + 43200), ROOT / 'full-jobs.json')
        assert report(ROOT, smoke=False)['completed']
        status.update(stage='completed', completed_unix=time.time())
except BaseException as exc:
    status.update(stage='held_or_failed', error=f'{type(exc).__name__}: {exc}')
    raise
finally:
    status['updated_unix'] = time.time()
    atomic_json(ROOT / 'runtime-status.json', status)
    if (ROOT / 'inputs.json').exists() or status['stage'] == 'completed':
        atomic_json(ROOT / 'status.json', status)
