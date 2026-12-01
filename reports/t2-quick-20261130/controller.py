"""Isolated A100 T2 queue: contracts, real four-rank flows, three paired arms, eval."""
from __future__ import annotations

import fcntl
import hashlib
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
ARMS = ('pair', 'unary', 'marginal')
ENV = {**os.environ, 'PYTHONPATH': str(SOURCE / 'src'), 'HF_HUB_OFFLINE': '1',
       'TRANSFORMERS_OFFLINE': '1', 'TRACE_WANDB': '0', 'TRACE_SWANLAB': '0',
       'WANDB_MODE': 'offline', 'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': '4',
       'MKL_NUM_THREADS': '4', 'TOKENIZERS_PARALLELISM': 'false',
       'PYTEST_DISABLE_PLUGIN_AUTOLOAD': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def status(stage, **fields):
    value = {'stage': stage, 'observed_unix': time.time(), **fields}
    write(ROOT / 'status.json', value)
    print(json.dumps(value), flush=True)


def verify_source():
    release = json.loads((ROOT / 'release.json').read_text())
    for name, expected in release['files'].items():
        if sha(ROOT / name) != expected:
            raise ValueError('frozen source differs: ' + name)
    return release


def free_gpus():
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                      '--format=csv,noheader,nounits'], text=True)
    free = {int(line.split(',')[0]): int(line.split(',')[1]) for line in output.splitlines()}
    if not all(free.get(i, 0) >= 30 * 1024 for i in range(4)):
        raise RuntimeError('GPU occupied; no unrelated process will be stopped')


def metadata_ready():
    index, marker = ROOT / 'eval-media-index.json', ROOT / 'eval-metadata-status.json'
    if not index.is_file() or not marker.is_file():
        return False
    try:
        value = json.loads(marker.read_text())
        cfg = json.loads((ROOT / 'protocol.json').read_text())
        expected = {name: cfg['evaluation'][name]['questions'] for name in ('nextqa', 'ovo')}
        return (value.get('complete') is True and value.get('questions') == expected
                and value.get('media_index_sha256') == sha(index))
    except (OSError, ValueError, KeyError):
        return False


def stop_owned_metadata(child):
    """Only clean up the metadata process created by this controller invocation."""
    if child is None or child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()


def run(name, command, *, cuda='', timeout=43200):
    verify_source()
    if cuda:
        free_gpus()
    logs = ROOT / 'logs'
    logs.mkdir(exist_ok=True)
    started = time.monotonic()
    with (logs / (name + '.log')).open('ab', buffering=0) as log:
        child = subprocess.Popen(command, cwd=SOURCE, env={**ENV, 'CUDA_VISIBLE_DEVICES': cuda},
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        status(name, pid=child.pid, command=command, log=str(logs / (name + '.log')))
        try:
            while child.poll() is None:
                if time.monotonic() - started > timeout:
                    raise TimeoutError(name)
                time.sleep(1)
            if child.returncode:
                raise RuntimeError(f'{name} exit{child.returncode}; inspect its log')
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
    with (ROOT / 'costs.jsonl').open('a') as log:
        log.write(json.dumps({'stage': name, 'wall_seconds': time.monotonic() - started,
                              'cuda_visible_devices': cuda, 'exit_code': child.returncode}) + '\n')


def train(arm, flow, flow_tag):
    cfg = json.loads((ROOT / 'protocol.json').read_text())
    cache_root = Path(cfg.get('shared_cache_root', str(ROOT)))
    folder = ROOT / 'flow' / flow_tag / arm if flow else ROOT / 'train' / arm
    command = [PYTHON, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
        '--nproc_per_node=4', '-m', 'trace_vl.core_vlm.train', '--model', cfg['model'],
        '--manifest', str(ROOT / ('flow.jsonl' if flow else 'train.jsonl')), '--out', str(folder),
        '--mode', 'grid', '--temporal', 'none', '--side-attention', arm, '--side-width', '256',
        '--history-blocks', '64', '--side-lr-factor', '10', '--pool-grid', '4', '4',
        '--recent-dense-steps', '2', '--steps', '64', '--pixels', '65536',
        '--updates', '256', '--accumulation', '1' if flow else '4', '--microbatch-size', '1',
        '--decode-workers', '4', '--prefetch-accumulation', '--rank', '8', '--lr', '0.00002', '--seed', '17',
        '--save-every', '16', '--cache-mb', '1024', '--timestamp-policy', 'native-index-fps',
        '--feature-cache', str(cache_root / ('flow-features' if flow else 'train-features')),
        '--init-checkpoint', cfg['common_initialization']['checkpoint'], '--native-check']
    if flow:
        command += ['--stop-after', '2']
    run(('flow-' if flow else 'train-') + arm, command, cuda='0,1,2,3', timeout=2400 if flow else 43200)
    metrics = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines()]
    assert metrics[-1]['update'] == (2 if flow else 256)
    assert all(m['reader_gradient_norm_after_clip'] > 0 and m['reader_parameter_update_l2'] > 0
               and m['lora_gradient_norm_after_clip'] > 0 and m['lora_parameter_update_l2'] > 0 for m in metrics)
    assert all(value > 0 for value in metrics[-1]['temporal_inner_gradient_norms_after_clip'].values())
    from trace_vl.core_vlm.train import checked_checkpoint
    checked_checkpoint(folder / ('checkpoint-000002' if flow else 'checkpoint-000256'),
                       json.loads((folder / 'run.json').read_text())['id'])
    return folder


def evaluate(dataset, arm):
    cfg = json.loads((ROOT / 'protocol.json').read_text())
    item = cfg['evaluation'][dataset]
    out = ROOT / 'eval' / dataset / arm
    base = [PYTHON, '-m', 'trace_vl.core_vlm.t2_evaluate', '--model', cfg['model'],
        '--checkpoint', str(ROOT / 'train' / arm / 'checkpoint-000256'),
        '--manifest', item['manifest'], '--out', str(out), '--feature-cache', str(ROOT / 'eval-features'),
        '--media-index', str(ROOT / 'eval-media-index.json'), '--steps', '64', '--pixels', '65536',
        '--shards', '4', '--expected-count', str(item['questions']), '--max-new-tokens', '8']
    free_gpus()
    children, handles = [], []
    try:
        for shard in range(4):
            handle = (ROOT / 'logs' / f'eval-{dataset}-{arm}-{shard}.log').open('ab', buffering=0)
            handles.append(handle)
            children.append(subprocess.Popen(base + ['--shard', str(shard)], cwd=SOURCE,
                env={**ENV, 'CUDA_VISIBLE_DEVICES': str(shard)}, stdin=subprocess.DEVNULL,
                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True))
        status('eval-' + dataset + '-' + arm, pids=[child.pid for child in children])
        begin = time.monotonic()
        while any(child.poll() is None for child in children):
            if any(child.returncode for child in children if child.poll() is not None):
                raise RuntimeError('evaluation shard failed: ' + dataset + '/' + arm)
            if time.monotonic() - begin > 43200:
                raise TimeoutError(dataset + '/' + arm)
            time.sleep(1)
        if any(child.returncode for child in children):
            raise RuntimeError('evaluation shard failed')
    finally:
        for child in children:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=20)
        for handle in handles:
            handle.close()
    run('report-' + dataset + '-' + arm, base + ['--report-only'], timeout=600)


def main():
    sys.path.insert(0, str(SOURCE / 'src'))
    with (ROOT / '.controller.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        release = verify_source()
        tag = release['id'][:12]
        tests = ['tests/test_temporal_relation.py', 'tests/test_t2_native.py', 'tests/test_t2_train.py',
                 'tests/test_t2_evaluate.py',
                 'tests/test_core_vlm_train.py', 'tests/test_core_vlm_native.py']
        run('contracts', [PYTHON, '-m', 'pytest', '-q', *tests], timeout=600)
        run('lint', ['/data/yyy/TRACE-VL/.venv/bin/ruff', 'check',
            *['src/trace_vl/core_vlm/' + name + '.py' for name in
              ('train', 'temporal_relation', 't2_native', 't2_validation', 't2_evaluate')], *tests], timeout=120)
        cfg = json.loads((ROOT / 'protocol.json').read_text())
        run('audit-cached-wrappers', [PYTHON, str(ROOT / 'audit_cached_wrappers.py'),
            '--root', str(ROOT), '--cache-root', cfg['shared_cache_root'],
            '--model', cfg['model']], timeout=600)
        run('qualify-train', [PYTHON, str(ROOT / 'qualify.py')], timeout=600)
        metadata = None
        try:
            if metadata_ready():
                status('eval-metadata-reused', media_index_sha256=sha(ROOT / 'eval-media-index.json'))
            else:
                with (ROOT / 'logs/eval-metadata.log').open('ab', buffering=0) as log:
                    metadata = subprocess.Popen([PYTHON, str(ROOT / 'qualify.py'), '--eval-index'],
                        cwd=SOURCE, env={**ENV, 'CUDA_VISIBLE_DEVICES': ''}, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            flows = {arm: train(arm, True, tag) for arm in ARMS}
            initial = [json.loads((folder / 'initialization.json').read_text()) for folder in flows.values()]
            assert len({entry['lora_sha256'] for entry in initial}) == 1
            assert len({entry['parameter_groups']['temporal']['sha256'] for entry in initial}) == 1
            flow_ids = [[json.loads(line)['question_ids_by_rank'] for line in
                        (folder / 'metrics.jsonl').read_text().splitlines()] for folder in flows.values()]
            assert flow_ids[0] == flow_ids[1] == flow_ids[2]
            status('flow-passed', four_gpu=True, flow_tag=tag, common_initialization_verified=True)
            for arm in ARMS:
                train(arm, False, tag)
            status('all-training-complete', updates_per_arm=256, qa_presentations_per_arm=4096,
                   distinct_questions=2418,
                   awaiting_eval_metadata=metadata is not None and metadata.poll() is None)
            if metadata is not None:
                metadata.wait(timeout=7200)
                if metadata.returncode:
                    raise RuntimeError('evaluation metadata failed; inspect log')
            if not metadata_ready():
                raise RuntimeError('evaluation metadata incomplete or index hash differs')
            for dataset in ('nextqa', 'ovo'):
                for arm in ARMS:
                    evaluate(dataset, arm)
            run('summarize', [PYTHON, str(ROOT / 'summarize.py')], timeout=600)
            status('completed', report=str(ROOT / 'final_report.json'))
        finally:
            stop_owned_metadata(metadata)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        status('held-or-failed', error=repr(error))
        raise
