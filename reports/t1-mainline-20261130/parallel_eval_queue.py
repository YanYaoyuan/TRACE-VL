"""A100-only execution wrapper: two independent inference arms per GPU wave.

The original controller, model source, protocol, commands and result identities
remain unchanged. Only process orchestration changes, with a frozen execution
receipt written under the original controller lock before any evaluation rows.
"""
from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WAVES = (('t1', 'plain'), ('t0', 'original_mixed'), ('original_full32',))
TRAINING_COMPLETE = 'training-completed-awaiting-fixed-development-evaluation'
MINIMUM_FREE_MIB = 32 * 1024


def load_original(path=None):
    path = Path(path) if path is not None else ROOT / 'evaluate_queue.py'
    spec = importlib.util.spec_from_file_location('trace_t1_original_eval_queue', path)
    if spec is None or spec.loader is None:
        raise RuntimeError('cannot import the original evaluation controller')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def event(original, stage, **values):
    """Only the parent writes this journal, just as for status and cost files."""
    value = {'event': stage, 'observed_unix': time.time(), **values}
    with (original.ROOT / 'evaluation_execution_events.jsonl').open('a') as handle:
        handle.write(json.dumps(value, sort_keys=True, allow_nan=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def wait_training_exit(original, timeout=1800):
    """The training controller publishes this stage after all torchrun exits."""
    deadline, last = time.monotonic() + timeout, 0.
    while True:
        path = original.ROOT / 'status.json'
        value = json.loads(path.read_text()) if path.is_file() else {}
        if (value.get('stage') == TRAINING_COMPLETE and value.get('updates_each') == 128
                and set(value.get('arms', [])) == set(original.TRAINED)):
            return
        if value.get('stage') == 'held-or-failed':
            raise RuntimeError('training controller failed; GPU evaluation remains held')
        now = time.monotonic()
        if now > deadline:
            raise TimeoutError('training processes have not published their successful exit')
        if now - last > 30:
            original.status('waiting-for-training-processes-to-exit-before-parallel-evaluation',
                            training_stage=value.get('stage'))
            last = now
        time.sleep(2)


def wait_free_gpus(original, timeout=900):
    deadline, last = time.monotonic() + timeout, 0.
    while True:
        output = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
        free = {int(line.split(',')[0]): int(line.split(',')[1]) for line in output.splitlines()}
        if all(free.get(index, 0) >= MINIMUM_FREE_MIB for index in range(4)):
            return
        now = time.monotonic()
        if now > deadline:
            raise TimeoutError('evaluation requires at least32 GiB free on each GPU0-3; no jobs interrupted')
        if now - last > 30:
            original.status('waiting-for-free-evaluation-gpus', free_mib=free,
                            required_free_mib=MINIMUM_FREE_MIB)
            last = now
        time.sleep(2)


def command(original, dataset, arm):
    """Exactly the original evaluate_dataset CLI; sharding is appended later."""
    full = arm == 'original_full32'
    result = [original.PYTHON, '-m', 'trace_vl.core_vlm.evaluate', '--model', original.MODEL,
              '--manifest', str(original.DEV / f'{dataset}.jsonl'),
              '--out', str(original.ROOT / 'eval' / dataset / arm),
              '--steps', '16', '--pixels', '65536', '--pool-grid', '4', '4',
              '--mode', 'full' if full else 'grid', '--recent-dense-steps', '0' if full else '2',
              '--timestamp-policy', 'native-index-fps', '--split', 'val', '--limit', '0',
              '--max-new-tokens', '8', '--mc-choice-score', '--shards', '4']
    if arm in original.TRAINED:
        result += ['--checkpoint', str(original.ROOT / 'train' / arm / 'checkpoint-000128')]
    return result


def tasks_for(original, dataset, arms):
    return [(command(original, dataset, arm) + ['--shard', str(index), '--device', 'cuda:0'], str(index))
            for arm in arms for index in range(4)]


def cleanup_children(processes):
    """Signal only groups created with start_new_session by this invocation."""
    for process in processes:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for process in processes:
        if process.poll() is None:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()


def cost_record(name, seconds, devices, completed):
    physical = sorted({device for device in devices if device})
    return {'job': name, 'wall_seconds': seconds, 'gpu_workers': sum(bool(d) for d in devices),
            'physical_gpu_count': len(physical), 'physical_devices': physical,
            'allocated_gpu_hours': seconds * len(physical) / 3600,
            'inference_process_wall_hours_upper_bound': seconds * sum(bool(d) for d in devices) / 3600,
            'completed': completed,
            'scope': 'reserved physical GPU wall time for this wave, including loading/hashing and '
                     'cleanup; two process residences on one GPU are not counted as two GPUs; '
                     'not kernel or deployment throughput'}


def run_workers(original, name, tasks, timeout=24 * 3600):
    """One parent launches/monitors a wave; no threads write shared files."""
    logs = original.ROOT / 'evaluation_logs'
    logs.mkdir(exist_ok=True)
    processes, handles, launched_devices = [], [], []
    begin, completed = time.monotonic(), False
    event(original, 'inference-wave-starting', job=name,
          tasks=[{'command': cmd, 'cuda_visible_devices': cuda} for cmd, cuda in tasks])
    try:
        for index, (cmd, cuda) in enumerate(tasks):
            handle = (logs / f'{name}-{index}.log').open('ab', buffering=0)
            handles.append(handle)
            process = subprocess.Popen(cmd, cwd=original.SOURCE,
                env={**original.ENV, 'CUDA_VISIBLE_DEVICES': cuda}, stdin=subprocess.DEVNULL,
                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            processes.append(process)
            launched_devices.append(cuda)
        original.status('running-fixed-development-evaluation', job=name,
                        pids=[process.pid for process in processes],
                        inference_processes=len(processes), physical_gpus=len(set(launched_devices)))
        while any(process.poll() is None for process in processes):
            failed = [process.returncode for process in processes
                      if process.poll() is not None and process.returncode]
            if failed:
                raise RuntimeError(f'{name} failed exits{failed}; inspect {logs}')
            if time.monotonic() - begin > timeout:
                raise TimeoutError(name)
            time.sleep(2)
        if any(process.returncode for process in processes):
            raise RuntimeError(f'{name} failed; inspect {logs}')
        completed = True
    finally:
        try:
            cleanup_children(processes)
        finally:
            for handle in handles:
                handle.close()
            cost = cost_record(name, time.monotonic() - begin, launched_devices, completed)
            with (original.ROOT / 'evaluation_costs.jsonl').open('a') as handle:
                handle.write(json.dumps(cost, sort_keys=True, allow_nan=False) + '\n')
            event(original, 'inference-wave-finished', job=name, completed=completed,
                  pids=[process.pid for process in processes],
                  returncodes=[process.returncode for process in processes])


def evaluate_dataset(original, dataset, rows):
    qualification = json.loads((original.ROOT / 'evaluation_qualification.json').read_text())
    for path in {row['video'] for row in rows}:
        expected = qualification['media'][path]
        actual = Path(path).stat()
        if (actual.st_size, actual.st_mtime_ns) != (expected['bytes'], expected['mtime_ns']):
            raise ValueError('development media changed after pre-scoring qualification: ' + path)
    wait_training_exit(original)
    for wave_index, arms in enumerate(WAVES):
        wait_free_gpus(original)
        tasks = tasks_for(original, dataset, arms)
        name = f'{dataset}-parallel-wave{wave_index}-' + '-'.join(arms)
        try:
            run_workers(original, name, tasks)
        except Exception as exc:
            # Completed question files retain their original identity; normal
            # evaluator recovery reuses them and fills only the missing rows.
            event(original, 'sequential-fallback', job=name, reason=repr(exc),
                  arms=list(arms), policy='same CLI, checkpoints, shards and outputs; no quality inspection')
            original.status('retrying-identical-evaluation-arms-sequentially', job=name,
                            error=repr(exc), arms=list(arms))
            for arm in arms:
                wait_free_gpus(original)
                run_workers(original, f'{dataset}-sequential-fallback-{arm}',
                            tasks_for(original, dataset, (arm,)))
    # No numerical summary is requested for an incomplete five-arm matrix.
    # Reports keep the original commands and execute in one serial parent.
    for arm in original.ARMS:
        original.jobs(f'{dataset}-{arm}-report',
                      [[*command(original, dataset, arm), '--report-only']], [''], timeout=600)


def install(original):
    if tuple(arm for wave in WAVES for arm in wave) != tuple(original.ARMS):
        raise ValueError('parallel waves differ from the original five-arm matrix')
    freeze = original.freeze_protocol

    def freeze_with_execution_receipt():
        protocol = freeze()  # Original runtime identity remains byte-for-byte frozen.
        path = original.ROOT / 'evaluation_execution_revision.json'
        # glob with explicit nesting avoids accepting scores produced before
        # the receipt, but does not inspect a prediction or its correctness.
        if not path.exists() and any((original.ROOT / 'eval').glob('*/*/questions/*.json')):
            raise ValueError('evaluation rows predate the execution revision')
        receipt = {'execution': 'two-independent-inference-arms-per-wave-v1',
                   'original_queue_sha256': original.sha(original.__file__),
                   'original_runtime_sha256': original.sha(original.ROOT / 'evaluation_runtime.json'),
                   'protocol_sha256': original.sha(original.ROOT / 'eval_protocol.json'),
                   'wrapper_sha256': original.sha(__file__), 'source': str(original.SOURCE),
                   'waves': [list(wave) for wave in WAVES],
                   'cuda_visible_devices_per_arm': ['0', '1', '2', '3'],
                   'minimum_free_mib_before_wave': MINIMUM_FREE_MIB,
                   'training_exit_stage': TRAINING_COMPLETE,
                   'fallback': 'on worker failure cleanup only own children, journal event, '
                               'retry the identical commands with one arm at a time once',
                   'cost': 'unique physical GPUs per wave; failed attempts included separately',
                   'reporting': 'original report commands serial after all five inference arms finish',
                   'unchanged': ['model/source', 'protocol', 'CLI arguments', 'final128 checkpoints',
                                 'question populations', 'four shards/arm', 'raw generation/scoring',
                                 'original runtime identity', 'result directories and final report']}
        original.write(path, receipt, immutable=True)
        event(original, 'execution-revision-verified', receipt_sha256=original.sha(path))
        return protocol

    original.freeze_protocol = freeze_with_execution_receipt
    original.evaluate_dataset = lambda dataset, rows: evaluate_dataset(original, dataset, rows)


def main():
    if not str(ROOT).startswith('/data/'):
        raise RuntimeError('this wrapper executes only in the A100 /data deployment')
    original = load_original()
    install(original)

    def terminate(_signum, _frame):
        raise KeyboardInterrupt('evaluation wrapper terminated; cleaning up owned workers')

    signal.signal(signal.SIGTERM, terminate)
    try:
        # Original main owns its existing singleton lock, qualification,
        # checkpoint/matching audits, cohort holds and final reporting.
        original.main()
    except BaseException as exc:
        original.status('held-or-failed', error=repr(exc), execution_wrapper=str(Path(__file__).name))
        raise


if __name__ == '__main__':
    main()
