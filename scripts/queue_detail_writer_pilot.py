#!/usr/bin/env python3
"""Run the pinned TRAIN writer pilot after its predecessor completes.

Scheduling uses completion and resource metadata only. No score is consulted.
The child commands generate real TRAIN labels, then train both matched writers;
they do not perform joint QA optimization or select a checkpoint using DEV.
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


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            value.update(chunk)
    return value.hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.queue-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def authenticate(config):
    need(config['schema'] == 'trace-detail-writer-pilot-queue-v1'
         and config['schedule_uses_quality_scores'] is False
         and config['joint_QA_training'] is False
         and [job['phase'] for job in config['jobs']] ==
         ['real-TRAIN-teacher-smoke', 'real-TRAIN-labels', 'writer-mean', 'writer-upper-tail'],
         'fixed_TRAIN_only_matched_writer_queue_required')
    for path, expected in config['source_sha256'].items():
        need(sha(path) == expected, 'queued_source_changed_' + path)
    predecessor = Path(config['predecessor_root'])
    need(sha(config['predecessor_config']) == config['predecessor_config_sha256'],
         'predecessor_config_changed')
    return predecessor


def ready(predecessor, expected):
    """Do not use a partial/held run or any accuracy to schedule the pilot."""
    path = predecessor / 'status.json'
    if not path.exists():
        return False
    value = read(path)
    need(value['config_sha256'] == expected, 'predecessor_identity_changed')
    need(value['phase'] != 'held', 'predecessor_failed_no_dependent_execution')
    if value['phase'] != 'complete':
        return False
    need(value.get('complete') is True and value.get('passed') is True
         and (predecessor / 'report.json').is_file(), 'complete_predecessor_receipt_required')
    return True


def verify_matched(root):
    runs = [read(root / 'train' / arm / 'run.json') for arm in ('mean', 'upper_tail')]
    finals = [read(root / 'train' / arm / 'completion.json') for arm in ('mean', 'upper_tail')]
    for key in ('initial_parameter_sha256', 'matched_recipe_sha256', 'label_manifest_sha256'):
        need(runs[0][key] == runs[1][key], 'matched_writer_difference_' + key)
    need(all(v['complete'] is True and v['update'] == 256 for v in finals)
         and finals[0]['actual_order_sha256'] == finals[1]['actual_order_sha256'],
         'complete_matched256_writer_exposures_required')
    return {'complete': True, 'updates_per_arm': 256,
            'matched_initialization_and_recipe': True, 'matched_actual_group_order': True,
            'joint_QA_training_started': False, 'QA_or_benchmark_gain_claimed': False}


def supervise(path):
    os.umask(0o077)
    config = read(path); predecessor = authenticate(config)
    root = Path(config['run_root']); (root / 'private').mkdir(parents=True, exist_ok=True)
    child = None
    with (root / 'private/.queue.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        def status(phase, **extra):
            atomic(root / 'queue-status.json', {'phase': phase, 'pid': os.getpid(),
                'unix': time.time(), 'config_sha256': sha(path),
                'schedule_uses_quality_scores': False, 'joint_QA_training_started': False, **extra})
        try:
            while not ready(predecessor, config['predecessor_config_sha256']):
                status('waiting-for-complete-controls', real_writer_training_started=False)
                time.sleep(30)
            while True:
                free = float(subprocess.check_output(['nvidia-smi', '-i', str(config['gpu']),
                    '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
                if free >= config['minimum_free_MiB']:
                    break
                status('waiting-for-free-GPU', free_MiB=free, real_writer_training_started=False)
                time.sleep(30)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(config['gpu']), USE_HUB_KERNELS='NO',
                HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONUNBUFFERED='1')
            env.pop('PYTHONPATH', None)
            for job in config['jobs']:
                authenticate(config)
                with (root / 'private' / (job['phase'] + '.log')).open('ab', buffering=0) as log:
                    child = subprocess.Popen(job['argv'], stdout=log, stderr=subprocess.STDOUT,
                        env=env, start_new_session=True)
                    while child.poll() is None:
                        status(job['phase'], child_pid=child.pid,
                            writer_training_process_launched=job['phase'].startswith('writer-'))
                        time.sleep(15)
                    need(child.returncode == 0, 'queued_job_failed_' + job['phase'])
            receipt = verify_matched(root)
            atomic(root / 'writer-pilot-completion.json', receipt)
            status('complete', **receipt, real_writer_training_started=True)
        except BaseException as error:
            import traceback
            (root / 'private/queue-error.txt').write_text(traceback.format_exc())
            status('held', error=str(error), error_type=type(error).__name__)
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    supervise(parser.parse_args().config.resolve())
