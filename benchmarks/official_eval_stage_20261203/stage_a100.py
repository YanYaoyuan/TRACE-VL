"""Stage committed CPU-only official-input tools without changing the checkout.

Run only on the A100 host. This starts an explicitly selected bounded phase;
it does not start model inference or automatically promote the sample to full.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

REPO = Path('/data/yyy/TRACE-VL')
PREFIX = Path('benchmarks')
PACKAGES = ('official_ovo_parallel_inputs_20261203', 'official_eval_control_20261203')
PYTHON = '/data/yyy/tracevl-ovo-moviepy-environment-20261202-002/venv/bin/python'
DEFAULT_STAGE = Path('/data/yyy/tracevl-official-eval-cpu-20261203-001')
DEFAULT_CONTROL = Path('/data/yyy/tracevl-runs/official-eval-cpu-20261203-001')
DEFAULT_PRODUCTION = Path('/nas-data/vlm/yyy/tracevl-official-inputs/ovo-moviepy-20261203-001')


def need(value, code):
    if not value:
        raise ValueError(code)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git_bytes(commit, name):
    return subprocess.check_output(['git', '-C', str(REPO), 'show', commit + ':' + str(name)], timeout=60)


def immutable(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        need(path.read_bytes() == raw, 'existing_staged_bytes_differ')
    else:
        with path.open('xb') as stream:
            stream.write(raw)


def record(path, value):
    immutable(path, (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode())


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--phase', choices=('sample', 'full'), default='sample')
    parser.add_argument('--stage', type=Path, default=DEFAULT_STAGE)
    parser.add_argument('--control-out', type=Path, default=DEFAULT_CONTROL)
    parser.add_argument('--production-out', type=Path, default=DEFAULT_PRODUCTION)
    args = parser.parse_args()
    need(re.fullmatch(r'[0-9a-f]{40}', args.commit), 'exact_commit_required')
    need(Path(PYTHON).is_file(), 'existing_isolated_moviepy_environment_required')
    stage = args.stage.resolve()
    need(stage.parent == Path('/data/yyy') and stage.name.startswith('tracevl-official-eval-cpu-'),
         'dedicated_A100_stage_required')
    need(args.control_out.resolve().parent == Path('/data/yyy/tracevl-runs')
         and args.production_out.resolve().parent == Path('/nas-data/vlm/yyy/tracevl-official-inputs'),
         'dedicated_control_and_NAS_output_required')
    stage.mkdir(parents=True, exist_ok=True)
    with (stage / '.stage.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifests = {}
        members = {}
        for package in PACKAGES:
            folder = PREFIX / package
            manifest_name = folder / 'source-manifest.json'
            raw = git_bytes(args.commit, manifest_name)
            manifest = json.loads(raw)
            need(manifest.get('source_only') is True, 'source_only_package_required')
            manifests[package] = sha(raw)
            members[str(manifest_name)] = raw
            for name, expected in manifest['files'].items():
                need(Path(name).name == name and name not in ('', '.', '..'), 'unsafe_source_member')
                member = str(folder / name)
                payload = git_bytes(args.commit, member)
                need(sha(payload) == expected, 'package_manifest_hash_differs')
                members[member] = payload
        own_name = PREFIX / 'official_eval_stage_20261203/stage_a100.py'
        own_raw = git_bytes(args.commit, own_name)
        need(Path(__file__).read_bytes() == own_raw, 'bootstrap_stager_bytes_differ')
        members[str(own_name)] = own_raw
        binding = {'git_commit': args.commit, 'package_manifests_sha256': manifests,
                   'stager_sha256': sha(own_raw), 'no_model_or_quality_execution': True}
        record(stage / 'stage-binding.json', binding)
        for name, raw in members.items():
            immutable(stage / name, raw)
        launch = stage / 'launch' / args.phase
        launch.mkdir(parents=True, exist_ok=True)
        if (launch / 'launched.json').exists():
            print('EXISTING_LAUNCH=' + (launch / 'launched.json').read_text(), flush=True)
            return
        need(not (launch / 'starting.json').exists(), 'inspect_previous_partial_launch_before_restart')
        producer = stage / PREFIX / PACKAGES[0]
        controller = stage / PREFIX / PACKAGES[1] / 'controller_a100.py'
        need(controller.is_file(), 'committed_controller_required')
        env = {key: value for key, value in os.environ.items() if key not in ('PYTHONPATH', 'VIRTUAL_ENV')}
        env.update({'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
                    'FFMPEG_BINARY': '/usr/bin/ffmpeg', 'IMAGEIO_FFMPEG_EXE': '/usr/bin/ffmpeg',
                    'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
        check_path = stage / 'launch/controller-CPU-checks.json'
        if not check_path.exists():
            check_log = stage / 'launch/controller-CPU.private.log'
            with check_log.open('ab', buffering=0) as output:
                check = subprocess.run([PYTHON, '-B', '-m', 'unittest', '-q', 'test_controller'],
                                       cwd=controller.parent, env=env, stdin=subprocess.DEVNULL,
                                       stdout=output, stderr=subprocess.STDOUT, timeout=300)
            need(check.returncode == 0, 'controller_CPU_contracts_failed_see_private_log')
            record(check_path, {**binding, 'passed': True, 'exit_code': 0,
                                'log_sha256': sha(check_log.read_bytes()), 'A100_only': True})
        else:
            checked = json.loads(check_path.read_bytes())
            need(all(checked[key] == value for key, value in binding.items()) and checked.get('passed') is True,
                 'controller_CPU_admission_binding_differs')
        command = [PYTHON, '-B', str(controller), '--stage-dir', str(producer),
                   '--out', str(args.control_out), '--production-out', str(args.production_out),
                   '--phase', args.phase]
        record(launch / 'starting.json', {**binding, 'phase': args.phase, 'started_unix': time.time()})
        with (launch / 'controller.private.log').open('ab', buffering=0) as log:
            child = subprocess.Popen(command, cwd=controller.parent, env=env,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        result = {**binding, 'phase': args.phase, 'pid': child.pid, 'started_unix': time.time(),
                  'command': command, 'status': 'started_not_yet_admitted_or_complete',
                  'control_out': str(args.control_out), 'production_out': str(args.production_out)}
        record(launch / 'launched.json', result)
        print('OFFICIAL_CPU_LAUNCH=' + json.dumps(result, sort_keys=True), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        code = str(error) if re.fullmatch(r'[A-Za-z0-9_]+', str(error)) else 'inspect_A100_private_stage_logs'
        print(json.dumps({'launched': False, 'hold_code': code, 'error_type': type(error).__name__}), flush=True)
        sys.exit(1)
