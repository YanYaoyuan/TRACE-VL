#!/usr/bin/env python3
"""Run TRAIN wiring smoke, two complete learned-writer QA arms, then score.

No optimizer is created. Each child has one explicit physical GPU mapping and
an independent original-reader instance. Only this controller's own process
groups may be terminated on failure; partial outputs remain resumable.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.learned-status-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def stop_owned_children(children, *, grace_seconds=10):
    """Stop only our still-running session leaders, then reap with a bound."""
    pending = []
    for child, _ in children:
        if child.poll() is None:
            try:
                if os.getpgid(child.pid) == child.pid:
                    os.killpg(child.pid, signal.SIGTERM)
                    pending.append(child)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + grace_seconds
    for child in pending:
        try:
            child.wait(timeout=max(.01, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                if os.getpgid(child.pid) == child.pid:
                    os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait(timeout=5)


def available_gpus(pool, busy=()):
    """One NVML query; use only sufficiently free, unassigned allowed cards."""
    table = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
        '--format=csv,noheader,nounits'], text=True, timeout=30)
    free = {}
    for line in table.strip().splitlines():
        index, memory = line.split(',')
        free[int(index.strip())] = float(memory.strip())
    return sorted((g for g in pool if g not in busy and free.get(g, 0) >= 16*1024),
                  key=lambda g: (-free[g], g))


def supervise(config_path, python, gpus):
    os.umask(0o077)
    config = read(config_path)
    root = Path(config['run_root']); (root / 'private').mkdir(parents=True, exist_ok=True)
    script = Path(__file__).with_name('evaluate_learned_detail.py')
    need(gpus and len(gpus) == len(set(gpus)) and all(0 <= g < 4 for g in gpus),
         'distinct_allowed_A100_GPU_pool_required')
    children = []
    mapping = {}
    lock = (root / 'private/.supervisor.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    def interrupted(signum, _frame):
        raise KeyboardInterrupt('supervisor received signal ' + str(signum))
    handlers = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    def status(phase, **extra):
        atomic(root / 'status.json', {'phase': phase, 'pid': os.getpid(),
            'unix': time.time(), 'config_sha256': sha(config_path), 'new_training_started': False,
            'GPU_pool': list(gpus), 'GPU_mapping': dict(mapping), **extra})
    def launch(arguments, gpu, name):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), USE_HUB_KERNELS='NO',
            HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
            OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONUNBUFFERED='1')
        env.pop('PYTHONPATH', None)
        log = (root / 'private' / (name + '.log')).open('ab', buffering=0)
        child = subprocess.Popen([python, '-B', str(script), '--config', str(config_path), *arguments],
            env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        children.append((child, log)); return child
    try:
        waiting_since = time.monotonic()
        while not (free := available_gpus(gpus)):
            need(time.monotonic()-waiting_since < 24*3600, 'GPU_resource_wait_timeout')
            status('waiting-for-free-GPU', required_free_MiB=16*1024, pending_arms=['mean', 'upper_tail'])
            time.sleep(30)
        smoke_gpu = free[0]
        smoke = launch(['--smoke'], smoke_gpu, 'TRAIN-smoke')
        began = time.monotonic()
        while smoke.poll() is None:
            need(time.monotonic()-began < 20*60, 'TRAIN_smoke_resource_timeout')
            status('real-TRAIN-wiring-smoke', child_pids=[smoke.pid]); time.sleep(10)
        need(smoke.returncode == 0, 'learned_writer_real_TRAIN_smoke_failed')
        pending, active = ['mean', 'upper_tail'], []
        waiting_since = time.monotonic()
        while pending or active:
            free = available_gpus(gpus, [gpu for _, _, gpu, _ in active])
            while pending and free:
                arm, gpu = pending.pop(0), free.pop(0)
                mapping[arm] = gpu
                active.append((arm, launch(['--arm', arm], gpu, arm), gpu, time.monotonic()))
            for arm, child, gpu, began in list(active):
                need(time.monotonic()-began < 4*3600, 'full512_resource_timeout_outputs_preserved')
                if child.poll() is not None:
                    need(child.returncode == 0, 'learned_writer_full512_failed_' + arm)
                    active.remove((arm, child, gpu, began))
                    waiting_since = time.monotonic()
            need(not pending or active or time.monotonic()-waiting_since < 24*3600,
                 'GPU_resource_wait_timeout')
            status('evaluating-complete512' if active else 'waiting-for-free-GPU',
                child_pids=[p.pid for _, p, _, _ in active],
                active_arms=[arm for arm, _, _, _ in active], pending_arms=list(pending))
            time.sleep(15)
        status('scoring-complete512')
        scorer = launch(['--score', '--out', str(root / 'report.json')], smoke_gpu, 'score')
        began = time.monotonic()
        while scorer.poll() is None:
            need(time.monotonic()-began < 10*60, 'complete_scoring_resource_timeout')
            status('scoring-complete512', child_pids=[scorer.pid]); time.sleep(5)
        need(scorer.returncode == 0 and read(root / 'report.json').get('complete') is True,
             'complete_learned_writer_report_required')
        status('complete', complete=True, passed=True)
    except BaseException as error:
        import traceback
        (root / 'private/error.txt').write_text(traceback.format_exc())
        status('held', passed=False, error=str(error), error_type=type(error).__name__)
        raise
    finally:
        for sig in handlers:
            signal.signal(sig, signal.SIG_IGN)
        try:
            stop_owned_children(children)
        finally:
            for _, log in children:
                log.close()
            lock.close()
            for sig, previous in handlers.items():
                signal.signal(sig, previous)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--python', required=True)
    parser.add_argument('--gpus', nargs='+', type=int, default=[0, 1, 2, 3])
    args = parser.parse_args()
    supervise(args.config.resolve(), args.python, args.gpus)
