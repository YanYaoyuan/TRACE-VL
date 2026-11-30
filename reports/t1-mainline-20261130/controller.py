"""A100-only, fail-closed joint-QA training queue for the frozen T1 pilot."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'source'
PYTHON = '/data/yyy/TRACE-VL/.venv/bin/python'
MODEL = '/data/yyy/tracevl-data/core-pool-probe-2efc7cc/model'
ARMS = {'plain': 'none', 't0': 'causal', 't1': 'causal-memory'}
ENV = {**os.environ, 'PYTHONPATH': str(SOURCE / 'src'), 'HF_HUB_OFFLINE': '1',
       'TRANSFORMERS_OFFLINE': '1', 'TRACE_WANDB': '0', 'TRACE_SWANLAB': '0',
       'WANDB_MODE': 'offline', 'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': '4',
       'MKL_NUM_THREADS': '4', 'TOKENIZERS_PARALLELISM': 'false',
       'PYTEST_DISABLE_PLUGIN_AUTOLOAD': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}


def record(value):
    value = {**value, 'observed_unix': time.time()}
    temporary = ROOT / 'status.json.partial'
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temporary, ROOT / 'status.json')
    print(json.dumps(value), flush=True)


def run(name, command, *, cuda='0,1,2,3', timeout=28800):
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                    '--format=csv,noheader,nounits'], text=True)
    if cuda:
        free = {int(line.split(',')[0]): int(line.split(',')[1]) for line in gpu.splitlines()}
        assert all(free[int(i)] >= 32*1024 for i in cuda.split(',')), 'GPU occupied; holding queue'
    log_path = ROOT / 'logs' / (name + '.log')
    log_path.parent.mkdir(exist_ok=True)
    with log_path.open('ab', buffering=0) as log:
        child = subprocess.Popen(command, cwd=SOURCE, env={**ENV, 'CUDA_VISIBLE_DEVICES': cuda},
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        begin = time.monotonic()
        record({'stage': name, 'pid': child.pid, 'log': str(log_path), 'command': command})
        try:
            while child.poll() is None:
                if time.monotonic()-begin > timeout:
                    raise TimeoutError(name)
                time.sleep(1)
            if child.returncode:
                raise RuntimeError(f'{name} failed: exit {child.returncode}; see {log_path}')
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
    print(f'COMPLETED {name} seconds={time.monotonic()-begin:.1f}', flush=True)


def train(arm, *, flow):
    folder = ROOT / ('flow' if flow else 'train') / arm
    command = [PYTHON, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
        '--nproc_per_node=4', '-m', 'trace_vl.core_vlm.train', '--model', MODEL,
        '--manifest', str(ROOT / ('flow.jsonl' if flow else 'train.jsonl')), '--out', str(folder),
        '--mode', 'grid', '--temporal', ARMS[arm], '--pool-grid', '4', '4',
        '--recent-dense-steps', '2', '--steps', '16', '--pixels', '65536',
        '--updates', '128', '--accumulation', '1' if flow else '4', '--microbatch-size', '1',
        '--decode-workers', '2', '--rank', '8', '--lr', '0.00002', '--seed', '17',
        '--save-every', '32', '--cache-mb', '1024', '--timestamp-policy', 'native-index-fps',
        '--feature-cache', str(ROOT / ('flow-features' if flow else 'train-features')), '--native-check']
    if flow:
        command += ['--stop-after', '2']
    run(('flow-' if flow else 'train-') + arm, command, timeout=1800 if flow else 28800)
    metrics = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines()]
    assert metrics[-1]['update'] == (2 if flow else 128)
    assert all(m['lora_gradient_norm_after_clip'] > 0 and m['lora_parameter_update_l2'] > 0 for m in metrics)
    if ARMS[arm] != 'none':
        assert all(m['temporal_gradient_norm_after_clip'] > 0 and m['temporal_parameter_update_l2'] > 0 for m in metrics)
    if arm == 't1' and flow:
        import math
        inner = metrics[-1]['temporal_inner_gradient_norms_after_clip']
        assert set(inner) == {'query.weight', 'key.weight', 'predict.weight', 'update.weight_hh', 'log_decay'}
        assert all(math.isfinite(v) and v > 0 for v in inner.values()), 'inner memory path has no QA gradient'
    from trace_vl.core_vlm.train import checked_checkpoint
    checked_checkpoint(folder / ('checkpoint-000002' if flow else 'checkpoint-000128'),
                       json.loads((folder / 'run.json').read_text())['id'])


def main():
    sys.path.insert(0, str(SOURCE / 'src'))
    paths = ['src/trace_vl/core_vlm/' + name + '.py' for name in
        ('causal_memory', 'native', 'temporal', 'train', 'evaluate', 'qa', 'preservation', 'experiment', 'mixed_experiment')]
    paths += ['tests/test_causal_memory.py', 'tests/test_core_causal_memory_integration.py']
    run('lint', ['/data/yyy/TRACE-VL/.venv/bin/ruff', 'check', *paths], cuda='', timeout=90)
    tests = ['tests/test_causal_memory.py', 'tests/test_core_causal_memory_integration.py',
        *['tests/test_core_vlm_' + n + '.py' for n in
          ('native', 'qa', 'batch', 'train', 'preservation', 'evaluate', 'mixed', 'experiment')]]
    run('contracts', [PYTHON, '-m', 'pytest', '-q', *tests], cuda='', timeout=600)
    record({'stage': 'awaiting-data-qualification'})
    deadline = time.monotonic() + 1800
    while not (ROOT / 'qualification.json').exists():
        if time.monotonic() > deadline:
            raise TimeoutError('data qualification not completed')
        time.sleep(2)
    qualification = json.loads((ROOT / 'qualification.json').read_text())
    assert qualification['complete'] and qualification['eligible_questions'] >= 30000
    import hashlib
    raw = (ROOT / 'train.jsonl').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == qualification['manifest_sha256']
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    # Engineering flow only; the real pilot below draws from the entire frozen population.
    flow_rows = sorted(rows, key=lambda r: hashlib.sha256(('T1-flow17:' + r['id']).encode()).hexdigest())[:32]
    (ROOT / 'flow.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in flow_rows))
    for arm in ('t1', 'plain', 't0'):
        train(arm, flow=True)
    initial = [json.loads((ROOT/'flow'/a/'initialization.json').read_text())['lora_sha256'] for a in ARMS]
    assert len(set(initial)) == 1, 'initial LoRA differs between arms'
    streams = [[json.loads(line)['question_ids_by_rank'] for line in
                (ROOT/'flow'/a/'metrics.jsonl').read_text().splitlines()] for a in ARMS]
    assert streams[0] == streams[1] == streams[2], 'unmatched flow QA order'
    record({'stage': 'flow-passed', 'arms': list(ARMS), 'four_rank_initial_lora_sha256': initial[0]})
    # T1 first delivers the requested model checkpoint promptly; all arms are fixed in advance.
    for arm in ('t1', 'plain', 't0'):
        train(arm, flow=False)
    record({'stage': 'training-completed-awaiting-fixed-development-evaluation',
            'arms': list(ARMS), 'updates_each': 128, 'qa_presentations_each': 2048})


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        record({'stage': 'held-or-failed', 'error': repr(exc)})
        raise
