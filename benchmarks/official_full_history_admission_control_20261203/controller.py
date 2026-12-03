"""Exact-commit stage plus finite TRAIN-only CPU/GPU admission bootstrap.

Authoring is source-only. All actual commands execute only on the A100 host.
No benchmark inference, scoring, process takeover or automatic retry occurs.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback

REPO = Path('/data/yyy/TRACE-VL')
MODEL_PYTHON = '/data/yyy/TRACE-VL/.venv/bin/python'
MOVIEPY_PYTHON = '/data/yyy/tracevl-ovo-moviepy-environment-20261202-002/venv/bin/python'
RUNTIME = 'official_full_history_runner_20261203'
PRODUCER = 'official_ovo_parallel_inputs_20261203'
CONTROL = 'official_full_history_admission_control_20261203'
PACKAGES = (RUNTIME, PRODUCER, CONTROL)
DEFAULT_STAGE = '/data/yyy/tracevl-official-full-history-admission-20261203-001'
DEFAULT_OUT = '/data/yyy/tracevl-runs/official-full-history-admission-control-20261203-001'
DEFAULT_CPU = '/data/yyy/tracevl-runs/official-eval-cpu-20261203-001'
HELD_CLOCK = '/data/yyy/tracevl-runs/official-ovo-held-clock-admission-20261202-001/export/clock-admission.json'
HELD_CLOCK_SHA = '68bf8fa04c61f2dff904a1400122ced2cfbfd95235ec8475ab7b92782bca79b4'
CONSTANTS = '/data/yyy/tracevl-official-protocol-prep-20261201-001/source/ovo/upstream/constant.py'
CORE_SHA = 'd718df29864cd5f43883fde76cfcf0907213e2d9cbbfda19989074fee3fb958c'
CLOCK_CODE_SHA = '6e1430b97e2de1eca5e75d18ac3f02644f2dde6e6b6e3f8a0b73185c1abb0572'
POLICY = 'official-full-history-TRAIN-only-admission-control-v1'


def need(value, code):
    if not value:
        raise ValueError(code)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def raw_sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    return raw_sha(json.dumps(value, sort_keys=True, allow_nan=False).encode())


def read(path):
    return json.loads(Path(path).read_bytes())


def immutable(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        need(path.read_bytes() == raw, 'existing_immutable_bytes_differ')
    else:
        with path.open('xb') as handle:
            handle.write(raw)


def record(path, value):
    immutable(path, (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode())


def status_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def clean_env(*, model=False, gpu=False):
    env = {key: value for key, value in os.environ.items() if key not in ('PYTHONPATH', 'VIRTUAL_ENV', 'PYTHONHOME')}
    env.update(CUDA_VISIBLE_DEVICES='0' if gpu else '', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               FFMPEG_BINARY='/usr/bin/ffmpeg', IMAGEIO_FFMPEG_EXE='/usr/bin/ffmpeg')
    if model:
        env.update(USE_HUB_KERNELS='NO', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   TRACE_WANDB='0', TRACE_SWANLAB='0', WANDB_MODE='offline', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    return env


def source_verify(stage, expected=None):
    actual = {}
    for package in PACKAGES:
        root = stage / 'benchmarks' / package
        manifest = read(root / 'source-manifest.json')
        need(manifest.get('source_only') is True and manifest.get('files'), 'source_only_complete_package_required')
        for name, fingerprint in manifest['files'].items():
            need(Path(name).name == name and sha(root / name) == fingerprint, 'staged_package_source_changed')
        actual[package] = sha(root / 'source-manifest.json')
    need(expected is None or actual == expected, 'staged_manifest_binding_changed')
    return actual


def clock_validate(path, *, expected_sha=None, producer_sha=None, new=False):
    fingerprint, value = sha(path), read(path)
    need(expected_sha is None or fingerprint == expected_sha, 'registered_clock_receipt_bytes_changed')
    need(value.get('complete') is True and value.get('passed') is True and value.get('engineering_only') is True
         and value.get('policy') == 'ovo-literal-moviepy-prefix-encoded-clock-v1'
         and value.get('actual_reader_iterator_and_decoded_output_compared') is True
         and value.get('benchmark_media_or_questions_read') == 0 and value.get('models_or_GPUs_used') is False
         and value.get('official_quality_result') is False, 'actual_passed_CPU_only_clock_admission_required')
    cases = value.get('cases', [])
    need(len(cases) == 6 and {case.get('case') for case in cases} == {f'{kind}-{i}' for kind in ('CFR', 'VFR') for i in range(3)}
         and all(case.get('passed') is True and case.get('independent_full_decode_passed') is True
                 and type(case.get('encoded_frame_count')) is int and case['encoded_frame_count'] >= 4
                 and case.get('MoviePy_iterator_frame_count') == case['encoded_frame_count'] for case in cases),
         'all_six_literal_clock_cases_required')
    files = value.get('source_files', {})
    need(set(files) == {'moviepy_clip_core.py', 'admit_moviepy_clocks_a100.py', 'produce_official_moviepy_a100.py'}
         and files['moviepy_clip_core.py'] == CORE_SHA and files['admit_moviepy_clocks_a100.py'] == CLOCK_CODE_SHA
         and re.fullmatch(r'[a-f0-9]{64}', files['produce_official_moviepy_a100.py'])
         and (producer_sha is None or files['produce_official_moviepy_a100.py'] == producer_sha),
         'clock_actual_producer_identity_differs')
    runtime = value.get('runtime', {})
    need(runtime.get('id') == digest({key: item for key, item in runtime.items() if key != 'id'})
         and runtime.get('versions', {}).get('moviepy') == '1.0.3'
         and sha(runtime['MoviePy_ffmpeg_path']) == runtime.get('MoviePy_ffmpeg_sha256')
         and runtime.get('source_files') and all(sha(name) == pin for name, pin in runtime['source_files'].items()),
         'actual_clock_MoviePy_runtime_source_changed')
    tools = value.get('tools', {})
    need(set(tools) == {'ffmpeg', 'ffprobe'}
         and all(sha(tool['path']) == tool['sha256'] for tool in tools.values()), 'clock_decoder_or_probe_bytes_changed')
    if new:
        need(runtime['MoviePy_ffmpeg_path'] == '/usr/bin/ffmpeg'
             and tools['ffmpeg']['path'] == '/usr/bin/ffmpeg' and tools['ffprobe']['path'] == '/usr/bin/ffprobe',
             'new_clock_must_match_selected_CPU_controller_environment')
    return fingerprint, value


def proc_start(pid):
    path = Path(f'/proc/{pid}/stat')
    if not path.is_file():
        return None
    return path.read_text().rsplit(')', 1)[1].split()[19]


def group_exists(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def stop_owned(child, pgid, started):
    need(pgid == child.pid and pgid > 1 and pgid != os.getpgrp(), 'captured_owned_child_group_required')
    current = proc_start(child.pid)
    need(current is None or current == started, 'reused_child_PID_no_signal_sent')
    if group_exists(pgid):
        os.killpg(pgid, signal.SIGTERM)
        deadline = time.monotonic() + 30
        while group_exists(pgid) and time.monotonic() < deadline:
            child.poll()
            time.sleep(.25)
        if group_exists(pgid):
            os.killpg(pgid, signal.SIGKILL)
    child.wait(timeout=10)


def worker(args):
    stage, out, cpu = args.stage.resolve(), args.out.resolve(), args.cpu_control.resolve()
    binding = read(stage / 'stage-binding.json')
    need(binding.get('commit') == args.commit, 'exact_worker_commit_binding_required')
    source_verify(stage, binding['package_manifests_sha256'])
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = (out / '.worker.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    need(not (out / 'private/worker-started.json').exists(), 'previous_worker_attempt_requires_manual_review_no_retry')
    record(out / 'private/worker-started.json', {'commit': args.commit, 'pid': os.getpid(), 'unix': time.time(), 'binding': binding})
    runtime = stage / 'benchmarks' / RUNTIME
    producer = stage / 'benchmarks' / PRODUCER
    logs = out / 'private/logs'
    logs.mkdir(parents=True, exist_ok=True)
    def publish(phase, **extra):
        value = {'phase': phase, 'unix': time.time(), 'pid': os.getpid(), 'commit': args.commit,
                 'benchmark_inference_launched': False, 'benchmark_quality_scored': False, **extra}
        status_write(out / 'status.json', value)
        print(json.dumps(value), flush=True)
    def stopped(_signal, _frame):
        raise KeyboardInterrupt('owned_admission_controller_stop_requested')
    signal.signal(signal.SIGTERM, stopped)
    signal.signal(signal.SIGINT, stopped)
    def run(name, command, timeout, env, cwd=runtime):
        path = logs / (name + '.private.log')
        child, pgid, start_identity = None, None, None
        began = time.monotonic()
        with path.open('xb') as output:
            try:
                child = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                    stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
                pgid, start_identity = os.getpgid(child.pid), proc_start(child.pid)
                need(pgid == child.pid and start_identity is not None, 'owned_child_identity_not_captured')
                record(out / 'private' / (name + '-child.json'), {'pid': child.pid, 'pgid': pgid,
                    'proc_start': start_identity, 'command': command, 'started_unix': time.time()})
                publish(name, child_pid=child.pid, running=True)
                while child.poll() is None:
                    need(time.monotonic() - began < timeout, 'bounded_owned_admission_phase_timeout')
                    time.sleep(1)
                need(child.returncode == 0, 'owned_phase_failed_see_private_log')
            finally:
                if child is not None and pgid is not None and start_identity is not None:
                    stop_owned(child, pgid, start_identity)
        result = {'passed': True, 'pid': child.pid, 'exit_code': child.returncode,
                  'wall_seconds': time.monotonic() - began, 'log_sha256': sha(path)}
        record(out / 'private' / (name + '-complete.json'), result)
        publish(name + '-complete', passed=True, wall_seconds=result['wall_seconds'], running=False)
        return result
    try:
        checks = run('CPU-four-contracts', [MODEL_PYTHON, '-B', '-m', 'unittest', '-q', 'test_contract'],
                     300, clean_env(model=True))
        text = (logs / 'CPU-four-contracts.private.log').read_text()
        need(re.findall(r'\bRan (\d+) tests? in\b', text) == ['4'] and re.search(r'(?m)^OK\s*$', text),
             'actual_four_CPU_contracts_required')
        publish('waiting-for-bound-new-CPU-clock', maximum_wait_seconds=3600)
        deadline = time.monotonic() + 3600
        accepted = None
        while accepted is None:
            candidates = []
            for path in sorted(cpu.glob('clock-admission-*/export/clock-admission.json')):
                try:
                    value = read(path)
                except (OSError, json.JSONDecodeError):
                    continue  # A receipt still being written is not admission.
                if value.get('complete') is not True or value.get('passed') is not True:
                    continue
                if value.get('source_files', {}).get('produce_official_moviepy_a100.py') != sha(producer / 'produce_official_moviepy_a100.py'):
                    continue
                fingerprint, value = clock_validate(path, producer_sha=sha(producer / 'produce_official_moviepy_a100.py'), new=True)
                candidates.append((fingerprint, path, value))
            if candidates:
                need(len({value[0] for value in candidates}) == 1, 'multiple_different_matching_clock_receipts_require_review')
                accepted = candidates[0]
                break
            need(time.monotonic() < deadline, 'one_hour_bound_new_clock_wait_exhausted')
            time.sleep(5)
        new_sha, new_path, _new_clock = accepted
        held_sha, _held = clock_validate(HELD_CLOCK, expected_sha=HELD_CLOCK_SHA)
        config = read(runtime / 'protocol.json')
        need(config.get('allowed_clock_admission_sha256') == [], 'fresh_default_empty_clock_allowlist_required')
        config['allowed_clock_admission_sha256'] = sorted({new_sha, held_sha})
        config_path = out / 'runtime-config.json'
        record(config_path, config)
        record(out / 'private/registered-clock-receipts.json', {'new': {'path': str(new_path), 'sha256': new_sha},
            'existing_held': {'path': HELD_CLOCK, 'sha256': held_sha}, 'runtime_config_sha256': sha(config_path)})
        publish('external-runtime-configuration-frozen', clock_admission_count=len(config['allowed_clock_admission_sha256']),
                runtime_config_sha256=sha(config_path))
        train_out = out / 'TRAIN-input'
        run('CPU-existing-TRAIN-MoviePy-prefix', [MOVIEPY_PYTHON, '-B', str(runtime / 'prepare_train_descriptor.py'),
            '--protocol', str(config_path), '--moviepy-core', str(producer / 'moviepy_clip_core.py'),
            '--admission', str(new_path), '--admission-sha256', new_sha, '--out', str(train_out)],
            1800, clean_env())
        descriptor = train_out / 'descriptor.json'
        need(descriptor.is_file() and read(descriptor).get('purpose') == 'TRAIN-engineering-only',
             'prepared_TRAIN_only_descriptor_required')
        model_out = out / 'model-admission'
        run('GPU0-three-subject-TRAIN-admission', [MODEL_PYTHON, '-B', str(runtime / 'admit.py'),
            '--protocol', str(config_path), '--descriptor', str(descriptor), '--constants', CONSTANTS,
            '--out', str(model_out)], 3600, clean_env(model=True, gpu=True))
        result_path = model_out / 'admission-receipt.json'
        result = read(result_path)
        need(result.get('complete') is True and result.get('passed') is True
             and result.get('engineering_only') is True and result.get('benchmark_questions_read') == 0
             and result.get('quality_scored') is False and result.get('protocol_sha256') == sha(config_path)
             and result.get('package_sha256') == sha(runtime / 'source-manifest.json')
             and set(result.get('subjects', {})) == {'full_full', 'grid_full', 'original4b_full'}
             and all(value.get('passed') is True for value in result['subjects'].values()),
             'complete_bound_three_subject_TRAIN_admission_required')
        final = {'complete': True, 'passed': True, 'engineering_only': True, 'policy': POLICY,
            'commit': args.commit, 'package_manifests_sha256': binding['package_manifests_sha256'],
            'CPU_contracts': checks, 'runtime_config_sha256': sha(config_path), 'registered_clock_sha256': sorted({new_sha, held_sha}),
            'TRAIN_descriptor_sha256': sha(descriptor), 'model_admission_receipt_sha256': sha(result_path),
            'subjects': ['full_full', 'grid_full', 'original4b_full'], 'benchmark_inference_launched': False,
            'benchmark_quality_scored': False, 'automatic_benchmark_promotion': False}
        record(out / 'export/admission-control-receipt.json', final)
        publish('TRAIN-only-admission-complete', passed=True, receipt_sha256=sha(out / 'export/admission-control-receipt.json'))
    except BaseException as error:
        (out / 'private/worker-error.txt').write_text(traceback.format_exc())
        code = str(error) if type(error) is ValueError and re.fullmatch(r'[A-Za-z0-9_]+', str(error)) else 'inspect_private_admission_logs'
        publish('held', passed=False, hold_code=code, error_type=type(error).__name__)
        raise


def bootstrap(args):
    need(re.fullmatch(r'[a-f0-9]{40}', args.commit), 'exact_commit_required')
    stage, out = args.stage.resolve(), args.out.resolve()
    need(stage.parent == Path('/data/yyy') and stage.name.startswith('tracevl-official-full-history-admission-')
         and out.parent == Path('/data/yyy/tracevl-runs') and out != stage, 'dedicated_A100_stage_and_output_required')
    need(Path(MODEL_PYTHON).is_file() and Path(MOVIEPY_PYTHON).is_file(), 'existing_A100_environments_required')
    members, manifests = {}, {}
    for package in PACKAGES:
        folder = Path('benchmarks') / package
        raw = subprocess.check_output(['git', '-C', str(REPO), 'show', args.commit + ':' + str(folder / 'source-manifest.json')], timeout=60)
        manifest = json.loads(raw)
        need(manifest.get('source_only') is True, 'source_only_committed_package_required')
        manifests[package] = raw_sha(raw)
        members[str(folder / 'source-manifest.json')] = raw
        for name, expected in manifest['files'].items():
            need(Path(name).name == name, 'safe_committed_package_member_required')
            path = str(folder / name)
            payload = subprocess.check_output(['git', '-C', str(REPO), 'show', args.commit + ':' + path], timeout=60)
            need(raw_sha(payload) == expected, 'committed_source_manifest_hash_differs')
            members[path] = payload
    own = str(Path('benchmarks') / CONTROL / 'controller.py')
    need(Path(__file__).read_bytes() == members[own], 'exact_committed_bootstrap_bytes_required')
    stage.mkdir(parents=True, exist_ok=True)
    with (stage / '.bootstrap.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = {'commit': args.commit, 'package_manifests_sha256': manifests, 'controller_sha256': raw_sha(members[own]),
                   'stage': str(stage), 'out': str(out), 'cpu_control': str(args.cpu_control.resolve())}
        record(stage / 'stage-binding.json', binding)
        for name, raw in members.items():
            immutable(stage / name, raw)
        launch = stage / 'launch'
        launch.mkdir(exist_ok=True)
        if (launch / 'launched.json').is_file():
            print('EXISTING_ADMISSION_LAUNCH=' + (launch / 'launched.json').read_text(), flush=True)
            return
        need(not (launch / 'starting.json').exists(), 'previous_partial_launch_requires_review_no_retry')
        record(launch / 'starting.json', {**binding, 'unix': time.time()})
        command = [MODEL_PYTHON, '-B', str(stage / own), '--_worker', '--commit', args.commit,
                   '--stage', str(stage), '--out', str(out), '--cpu-control', str(args.cpu_control.resolve())]
        with (launch / 'worker.private.log').open('ab', buffering=0) as log:
            child = subprocess.Popen(command, cwd=stage, env=clean_env(model=True), stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        result = {**binding, 'pid': child.pid, 'started_unix': time.time(),
                  'status': 'detached_TRAIN_admission_controller_started_not_admitted', 'benchmark_inference_launched': False}
        record(launch / 'launched.json', result)
        print('OFFICIAL_TRAIN_ADMISSION_LAUNCH=' + json.dumps(result), flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--stage', type=Path, default=Path(DEFAULT_STAGE))
    parser.add_argument('--out', type=Path, default=Path(DEFAULT_OUT))
    parser.add_argument('--cpu-control', type=Path, default=Path(DEFAULT_CPU))
    parser.add_argument('--_worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    worker(args) if args._worker else bootstrap(args)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        code = str(error) if type(error) is ValueError and re.fullmatch(r'[A-Za-z0-9_]+', str(error)) else 'inspect_private_admission_control_logs'
        print(json.dumps({'started_or_passed': False, 'hold_code': code, 'error_type': type(error).__name__}), flush=True)
        raise SystemExit(1)
