"""Isolated R/F native-path control queue; no new learned visual modules."""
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
ARMS = ('recent', 'full')
SUBJECTS = ('initial_recent', 'recent', 'full')
ENV = {**os.environ, 'PYTHONPATH': str(SOURCE / 'src'), 'HF_HUB_OFFLINE': '1',
       'TRANSFORMERS_OFFLINE': '1', 'TRACE_WANDB': '0', 'TRACE_SWANLAB': '0',
       'WANDB_MODE': 'offline', 'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': '4',
       'MKL_NUM_THREADS': '4', 'TOKENIZERS_PARALLELISM': 'false',
       'PYTEST_DISABLE_PLUGIN_AUTOLOAD': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def write(path, value):
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def status(stage, **fields):
    value = {'stage': stage, 'observed_unix': time.time(), **fields}
    write(ROOT / 'status.json', value)
    print(json.dumps(value), flush=True)


def verify_source():
    release = read(ROOT / 'release.json')
    for name, expected in release['files'].items():
        if sha(ROOT / name) != expected:
            raise ValueError('frozen source differs: ' + name)
    return release


def free_gpus():
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                     '--format=csv,noheader,nounits'], text=True)
    available = {int(line.split(',')[0]): int(line.split(',')[1]) for line in output.splitlines()}
    if not all(available.get(i, 0) >= 30 * 1024 for i in range(4)):
        raise RuntimeError('GPU occupied; no unrelated process will be stopped')


def stop_child(child):
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=20)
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
    (ROOT / 'logs').mkdir(exist_ok=True)
    began = time.monotonic()
    with (ROOT / 'logs' / (name + '.log')).open('ab', buffering=0) as log:
        child = subprocess.Popen(command, cwd=SOURCE, env={**ENV, 'CUDA_VISIBLE_DEVICES': cuda},
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        status(name, pid=child.pid, command=command)
        try:
            child.wait(timeout=timeout)
            if child.returncode:
                raise RuntimeError(f'{name} exited {child.returncode}; inspect its log')
        finally:
            stop_child(child)
    with (ROOT / 'costs.jsonl').open('a') as stream:
        stream.write(json.dumps({'stage': name, 'wall_seconds': time.monotonic() - began,
                                 'cuda_visible_devices': cuda, 'exit_code': child.returncode}) + '\n')


def inherit_assets(cfg):
    from trace_vl.core_vlm.train import checked_checkpoint

    parent = Path(cfg['parent_t2_root'])
    for name in cfg['data']['inherit_files']:
        source, target = parent / name, ROOT / name
        expected = sha(source)
        if target.exists() and sha(target) != expected:
            raise ValueError('inherited asset differs: ' + name)
        if not target.exists():
            temporary = target.with_name(target.name + '.partial')
            temporary.write_bytes(source.read_bytes())
            os.replace(temporary, target)
    if sha(ROOT / 'train.jsonl') != cfg['data']['manifest_sha256']:
        raise ValueError('qualified TRAIN manifest differs')
    if sha(ROOT / 'schedule.json') != cfg['data']['schedule_sha256']:
        raise ValueError('qualified QA schedule differs')
    if sha(ROOT / 'qualification.json') != cfg['data']['parent_qualification_sha256']:
        raise ValueError('parent qualification changed')
    marker = read(ROOT / 'eval-metadata-status.json')
    expected_counts = {name: cfg['evaluation'][name]['questions'] for name in ('nextqa', 'ovo')}
    if (marker.get('complete') is not True or marker['questions'] != expected_counts
            or marker['media_index_sha256'] != sha(ROOT / 'eval-media-index.json')):
        raise ValueError('inherited evaluation metadata is incomplete or changed')
    package = SOURCE / 'src/trace_vl/core_vlm'
    for name, expected in cfg['data']['visual_producer_hashes'].items():
        if sha(package / name) != expected:
            raise ValueError('shared visual producer changed: ' + name)
    checkpoint = Path(cfg['common_initialization']['checkpoint'])
    parent_run = read(checkpoint.parent / 'run.json')
    receipt = checked_checkpoint(checkpoint, parent_run['id'])
    if receipt != cfg['common_initialization']['receipt']:
        raise ValueError('common Plain128 checkpoint authentication differs')
    write(ROOT / 'inherited-assets.json', {'complete': True, 'parent': str(parent),
        'files': {name: sha(ROOT / name) for name in cfg['data']['inherit_files']},
        'common_checkpoint': receipt, 'visual_producers': cfg['data']['visual_producer_hashes']})


def train(arm, flow, tag):
    from trace_vl.core_vlm.train import checked_checkpoint

    cfg = read(ROOT / 'protocol.json')
    folder = ROOT / 'flow' / tag / arm if flow else ROOT / 'train' / arm
    command = [PYTHON, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', '--nproc_per_node=4',
        '-m', 'trace_vl.core_vlm.train', '--model', cfg['model'],
        '--manifest', str(ROOT / ('flow.jsonl' if flow else 'train.jsonl')), '--out', str(folder),
        '--mode', 'grid', '--temporal', 'none', '--side-attention', 'none',
        '--native-prefix', cfg['training']['arms'][arm]['native_prefix'], '--allow-native-observation-migration',
        '--pool-grid', '4', '4', '--recent-dense-steps', '2', '--steps', '64', '--pixels', '65536',
        '--updates', '256', '--accumulation', '1' if flow else '4', '--microbatch-size', '1',
        '--decode-workers', '4', '--prefetch-accumulation', '--rank', '8', '--lr', '0.00002', '--seed', '17',
        '--save-every', '16', '--cache-mb', '1024', '--timestamp-policy', 'native-index-fps',
        '--feature-cache', str(Path(cfg['shared_cache_root']) / ('flow-features' if flow else 'train-features')),
        '--init-checkpoint', cfg['common_initialization']['checkpoint'], '--native-check']
    if flow:
        command += ['--stop-after', '2']
    run(('flow-' if flow else 'train-') + arm, command, cuda='0,1,2,3', timeout=2400 if flow else 43200)
    metrics = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines() if line.strip()]
    expected = 2 if flow else 256
    if (metrics[-1]['update'] != expected or any(entry['lora_gradient_norm_after_clip'] <= 0
            or entry['lora_parameter_update_l2'] <= 0 for entry in metrics)):
        raise ValueError('native LoRA update flow failed: ' + arm)
    initial = read(folder / 'initialization.json')
    if initial['parameter_groups']['temporal']['parameters'] != 0:
        raise ValueError('native control allocated a learned visual module')
    checked_checkpoint(folder / f'checkpoint-{expected:06d}', read(folder / 'run.json')['id'])
    return folder


def evaluate(dataset, subject, smoke=False):
    cfg = read(ROOT / 'protocol.json')
    item = cfg['evaluation'][dataset]
    if smoke and subject != 'initial_recent':
        raise ValueError('engineering evaluator smoke uses only the read-only initializer')
    out = ROOT / ('smoke' if smoke else 'eval') / dataset / subject
    checkpoint = (cfg['common_initialization']['checkpoint'] if subject == 'initial_recent'
                  else str(ROOT / 'train' / subject / 'checkpoint-000256'))
    shared = Path(cfg['evaluation']['shared_eval_root'])
    command = [PYTHON, '-m', 'trace_vl.core_vlm.native_path_evaluate', '--subject', subject,
        '--model', cfg['model'], '--checkpoint', checkpoint, '--manifest', item['manifest'],
        '--out', str(out), '--shared-eval-root', str(shared),
        '--feature-cache', str(shared / 'eval-features'), '--media-index', str(ROOT / 'eval-media-index.json'),
        '--steps', '64', '--pixels', '65536', '--shards', '4', '--expected-count', str(item['questions']),
        '--max-new-tokens', '8']
    pending_shards = list(range(4))
    if smoke:
        command += ['--question-limit-per-shard', '1']
        if (out / 'run.json').is_file():
            existing = read(out / 'run.json')
            for name, expected in existing['code'].items():
                if sha(SOURCE / 'src/trace_vl/core_vlm' / name) != expected:
                    raise ValueError('smoke source identity differs')
            expected_files = {shard: out / 'questions' / (
                hashlib.sha256(existing['ids'][shard].encode()).hexdigest() + '.json') for shard in range(4)}
            completed = {shard for shard, path in expected_files.items() if path.is_file()}
            actual = set((out / 'questions').glob('*.json'))
            if actual != {expected_files[shard] for shard in completed}:
                raise ValueError('smoke contains unexpected question units')
            pending_shards = [shard for shard in range(4) if shard not in completed]
    verify_source()
    if pending_shards:
        free_gpus()
    children, handles = [], []
    try:
        for shard in pending_shards:
            prefix = 'smoke' if smoke else 'eval'
            handle = (ROOT / 'logs' / f'{prefix}-{dataset}-{subject}-{shard}.log').open('ab', buffering=0)
            handles.append(handle)
            children.append(subprocess.Popen(command + ['--shard', str(shard)], cwd=SOURCE,
                env={**ENV, 'CUDA_VISIBLE_DEVICES': str(shard)}, stdin=subprocess.DEVNULL,
                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True))
        status(('smoke-' if smoke else 'eval-') + dataset + '-' + subject, pids=[child.pid for child in children])
        began = time.monotonic()
        while any(child.poll() is None for child in children):
            if any(child.returncode for child in children if child.poll() is not None):
                raise RuntimeError('native evaluation shard failed')
            if time.monotonic() - began > 43200:
                raise TimeoutError('native evaluation timeout')
            time.sleep(1)
        if any(child.returncode for child in children):
            raise RuntimeError('native evaluation shard failed')
    finally:
        for child in children:
            stop_child(child)
        for handle in handles:
            handle.close()
    if smoke:
        count = len(list((out / 'questions').glob('*.json')))
        if count != 4 or (out / 'report.json').exists():
            raise ValueError('smoke must contain four question units and no quality report')
        write(out / 'smoke-receipt.json', {'complete': True, 'dataset': dataset,
            'subject': subject, 'question_files': count, 'quality_inspected': False,
            'scope': 'four-shard engineering load/cache/generation check; no accuracy or NLL summary',
            'run_sha256': sha(out / 'run.json')})
        return
    run('report-' + dataset + '-' + subject, command + ['--report-only'], timeout=600)


def main():
    sys.path.insert(0, str(SOURCE / 'src'))
    with (ROOT / '.controller.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        release = verify_source()
        tests = ['tests/test_native_recent.py', 'tests/test_native_observation_migration.py',
                 'tests/test_native_path_evaluate.py', 'tests/test_core_vlm_train.py',
                 'tests/test_core_vlm_native.py', 'tests/test_t2_native.py', 'tests/test_t2_train.py']
        run('contracts', [PYTHON, '-m', 'pytest', '-q', *tests], timeout=600)
        run('lint', ['/data/yyy/TRACE-VL/.venv/bin/ruff', 'check',
            'src/trace_vl/core_vlm/train.py', 'src/trace_vl/core_vlm/native_recent.py',
            'src/trace_vl/core_vlm/native_path_evaluate.py', *tests], timeout=120)
        inherit_assets(read(ROOT / 'protocol.json'))
        flows = {arm: train(arm, True, release['id'][:12]) for arm in ARMS}
        initial = [read(folder / 'initialization.json') for folder in flows.values()]
        if len({item['lora_sha256'] for item in initial}) != 1:
            raise ValueError('native flow initial LoRA differs')
        schedules = [[json.loads(line)['question_ids_by_rank'] for line in
                      (folder / 'metrics.jsonl').read_text().splitlines()] for folder in flows.values()]
        if schedules[0] != schedules[1]:
            raise ValueError('native flow QA order differs')
        status('native-flows-passed', four_gpu=True, no_added_visual_parameters=True)
        for dataset in ('nextqa', 'ovo'):
            evaluate(dataset, 'initial_recent', smoke=True)
        status('native-evaluator-smokes-passed', question_files_each=4, quality_inspected=False)
        for arm in ARMS:
            train(arm, False, release['id'][:12])
        status('all-training-complete', updates_per_arm=256, qa_presentations_per_arm=4096)
        for dataset in ('nextqa', 'ovo'):
            for subject in SUBJECTS:
                evaluate(dataset, subject)
        run('summarize', [PYTHON, str(ROOT / 'summarize.py')], timeout=600)
        status('completed', report=str(ROOT / 'final_report.json'))


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        status('held-or-failed', error=repr(error))
        raise
