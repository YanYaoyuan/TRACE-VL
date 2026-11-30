"""CPU/mocked orchestration contracts; execute on A100 or CI, not the authoring PC."""
import importlib.util
import json
import signal
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('t1_parallel_eval_under_test', HERE / 'parallel_eval_queue.py')
parallel = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(parallel)


@pytest.fixture
def original(tmp_path):
    module = parallel.load_original(HERE / 'evaluate_queue.py')
    module.ROOT = tmp_path
    module.SOURCE = tmp_path / 'source'
    module.SOURCE.mkdir()
    module.DEV = tmp_path / 'dev'
    module.status = lambda *_args, **_kwargs: None
    media = tmp_path / 'video.mp4'
    media.write_bytes(b'unchanged media')
    info = media.stat()
    (tmp_path / 'evaluation_qualification.json').write_text(json.dumps(
        {'media': {str(media): {'bytes': info.st_size, 'mtime_ns': info.st_mtime_ns}}}))
    module.test_rows = [{'video': str(media)}]
    return module


def test_every_worker_and_report_command_matches_original_controller_exactly(original, monkeypatch):
    calls = []
    original.jobs = lambda name, commands, devices, **_kwargs: calls.append((name, commands, devices))
    monkeypatch.setattr(original.subprocess, 'check_output',
                        lambda *_args, **_kwargs: '0,40960\n1,40960\n2,40960\n3,40960\n')
    original.evaluate_dataset('nextqa', original.test_rows)
    assert len(calls) == 10  # Four-shard inference, then report, for each original arm.
    for index, arm in enumerate(original.ARMS):
        inference, report = calls[2 * index:2 * index + 2]
        actual = parallel.tasks_for(original, 'nextqa', (arm,))
        assert [cmd for cmd, _ in actual] == inference[1]
        assert [device for _, device in actual] == inference[2] == ['0', '1', '2', '3']
        assert [[*parallel.command(original, 'nextqa', arm), '--report-only']] == report[1]
        assert report[2] == ['']


def test_two_arm_waves_and_all_five_complete_before_serial_reports(original, monkeypatch):
    stages = []
    monkeypatch.setattr(parallel, 'wait_training_exit', lambda _original: stages.append('training-exited'))
    monkeypatch.setattr(parallel, 'wait_free_gpus', lambda _original: None)
    monkeypatch.setattr(parallel, 'run_workers',
                        lambda _original, name, tasks: stages.append(('wave', name, tasks)))
    original.jobs = lambda name, commands, devices, **_kwargs: stages.append(('report', name))
    parallel.evaluate_dataset(original, 'nextqa', original.test_rows)
    assert stages[0] == 'training-exited'
    waves = [item for item in stages if isinstance(item, tuple) and item[0] == 'wave']
    assert [len(item[2]) for item in waves] == [8, 8, 4]
    assert [[device for _, device in item[2]] for item in waves] == [
        ['0', '1', '2', '3'] * 2, ['0', '1', '2', '3'] * 2, ['0', '1', '2', '3']]
    assert [item[0] for item in stages[1:]] == ['wave'] * 3 + ['report'] * 5
    destinations = [cmd[cmd.index('--out') + 1] for item in waves for cmd, _ in item[2]]
    assert len(set(destinations)) == 5
    assert all(destinations.count(dest) == 4 for dest in set(destinations))


def test_failed_pair_retries_identical_commands_one_arm_at_a_time(original, monkeypatch):
    calls = []
    monkeypatch.setattr(parallel, 'wait_training_exit', lambda _original: None)
    monkeypatch.setattr(parallel, 'wait_free_gpus', lambda _original: None)
    original.jobs = lambda *_args, **_kwargs: None

    def execute(_original, name, tasks):
        calls.append((name, tasks))
        if len(calls) == 1:
            raise RuntimeError('mock CUDA OOM')

    monkeypatch.setattr(parallel, 'run_workers', execute)
    parallel.evaluate_dataset(original, 'nextqa', original.test_rows)
    assert [len(tasks) for _, tasks in calls] == [8, 4, 4, 8, 4]
    assert calls[1][1] == calls[0][1][:4]
    assert calls[2][1] == calls[0][1][4:]
    events = [json.loads(line) for line in (original.ROOT / 'evaluation_execution_events.jsonl').read_text().splitlines()]
    assert [item['event'] for item in events] == ['sequential-fallback']
    assert events[0]['arms'] == ['t1', 'plain']


def test_cost_counts_four_physical_gpus_not_eight_processes():
    record = parallel.cost_record('wave', 900., ['0', '1', '2', '3'] * 2, False)
    assert record['gpu_workers'] == 8 and record['physical_gpu_count'] == 4
    assert record['allocated_gpu_hours'] == 1.
    assert record['inference_process_wall_hours_upper_bound'] == 2.
    assert record['completed'] is False
    assert parallel.cost_record('cpu', 900., [''], True)['allocated_gpu_hours'] == 0.


def test_cleanup_signals_only_owned_live_child_groups_and_escalates_stalled_child(monkeypatch):
    calls = []

    class Child:
        def __init__(self, pid, stalled=False, done=False):
            self.pid, self.stalled, self.done = pid, stalled, done

        def poll(self):
            return 0 if self.done else None

        def wait(self, timeout=None):
            if self.stalled and not self.done:
                raise subprocess.TimeoutExpired('owned fake child', timeout)
            self.done = True

    children = [Child(101), Child(202, stalled=True), Child(303, done=True)]

    def killpg(pid, sig):
        calls.append((pid, sig))
        child = next(value for value in children if value.pid == pid)
        if sig == signal.SIGKILL or not child.stalled:
            child.done = True

    monkeypatch.setattr(parallel.os, 'killpg', killpg)
    parallel.cleanup_children(children)
    assert calls == [(101, signal.SIGTERM), (202, signal.SIGTERM), (202, signal.SIGKILL)]
    assert all(child.done for child in children)


def test_no_gpu_worker_starts_before_training_completion_and_free_memory(original, monkeypatch):
    calls = []
    (original.ROOT / 'status.json').write_text(json.dumps({'stage': 'train-t0'}))
    monkeypatch.setattr(parallel.subprocess, 'check_output', lambda *_a, **_k: calls.append('nvidia-smi'))
    with pytest.raises(TimeoutError, match='training processes'):
        parallel.wait_training_exit(original, timeout=-1)
    assert calls == []
    monkeypatch.setattr(parallel.subprocess, 'check_output',
                        lambda *_a, **_k: '0,40960\n1,40960\n2,40960\n3,31000\n')
    with pytest.raises(TimeoutError, match='32 GiB'):
        parallel.wait_free_gpus(original, timeout=-1)


def test_worker_failure_cleans_up_owned_child_and_records_failed_physical_cost(original, monkeypatch):
    children, signalled = [], []

    class Child:
        def __init__(self, pid, returncode):
            self.pid, self.returncode = pid, returncode

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            self.returncode = -15
            return self.returncode

    def spawn(_cmd, **kwargs):
        assert kwargs['start_new_session'] is True
        child = Child(101 + len(children), 1 if not children else None)
        children.append(child)
        return child

    def killpg(pid, sig):
        signalled.append((pid, sig))
        next(child for child in children if child.pid == pid).returncode = -15

    monkeypatch.setattr(parallel.subprocess, 'Popen', spawn)
    monkeypatch.setattr(parallel.os, 'killpg', killpg)
    with pytest.raises(RuntimeError, match='failed exits'):
        parallel.run_workers(original, 'mock-pair', [(['no execution'], '0'), (['no execution'], '0')])
    assert signalled == [(102, signal.SIGTERM)]
    costs = [json.loads(line) for line in (original.ROOT / 'evaluation_costs.jsonl').read_text().splitlines()]
    assert len(costs) == 1 and costs[0]['completed'] is False
    assert costs[0]['physical_gpu_count'] == 1 and costs[0]['gpu_workers'] == 2


def test_original_freeze_runs_then_execution_receipt_without_modifying_runtime(original):
    runtime = original.ROOT / 'evaluation_runtime.json'
    protocol = original.ROOT / 'eval_protocol.json'
    runtime.write_text('{"original": "unchanged"}\n')
    protocol.write_text('{"protocol": "unchanged"}\n')
    calls = []
    original.freeze_protocol = lambda: calls.append('original-freeze') or {'unchanged': True}
    parallel.install(original)
    before = runtime.read_bytes(), protocol.read_bytes()
    assert original.freeze_protocol() == {'unchanged': True}
    assert calls == ['original-freeze']
    receipt = json.loads((original.ROOT / 'evaluation_execution_revision.json').read_text())
    assert receipt['original_runtime_sha256'] == original.sha(runtime)
    assert receipt['original_queue_sha256'] == original.sha(original.__file__)
    assert receipt['protocol_sha256'] == original.sha(protocol)
    assert receipt['waves'] == [['t1', 'plain'], ['t0', 'original_mixed'], ['original_full32']]
    assert (runtime.read_bytes(), protocol.read_bytes()) == before


def test_first_execution_receipt_rejects_preexisting_rows(original):
    (original.ROOT / 'evaluation_runtime.json').write_text('{}')
    (original.ROOT / 'eval_protocol.json').write_text('{}')
    old = original.ROOT / 'eval' / 'nextqa' / 't1' / 'questions'
    old.mkdir(parents=True)
    (old / 'one.json').write_text('{"answer": "not inspected"}')
    original.freeze_protocol = lambda: {}
    parallel.install(original)
    with pytest.raises(ValueError, match='predate'):
        original.freeze_protocol()
