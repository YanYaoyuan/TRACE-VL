"""Stage an exact Git revision and start the bounded A100-only experiment.

Run through the existing authorized A100 checkout, never on the authoring PC.
No checkout changes, dependency installation, unrelated process termination or
automatic replacement of an already launched queue are performed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

REPO = Path('/data/yyy/TRACE-VL')
PYTHON = str(REPO / '.venv/bin/python')
PROPOSAL = Path('research_proposals/f_input_budget_20261202')
SOURCE = '/data/yyy/tracevl-ordered-training-integration-20261201-002/source/src'
QUALITY = Path('/data/yyy/tracevl-runs/f-input-budget-20261202-002')
DATA = Path('/data/yyy/tracevl-data/f-bottleneck-nextqa-dev-20261202-002')


def require(value, code):
    if not value:
        raise ValueError(code)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git_bytes(revision, name):
    return subprocess.check_output(['git', '-C', str(REPO), 'show', revision + ':' + str(name)])


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def run_check(name, command, cwd, env, logs):
    path = logs / (name + '.private.log')
    with path.open('ab', buffering=0) as output:
        result = subprocess.run(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                stdout=output, stderr=subprocess.STDOUT, timeout=300)
    require(result.returncode == 0, name.replace('-', '_') + '_failed_see_private_log')
    return {'passed': True, 'exit_code': 0, 'log_sha256': sha(path.read_bytes())}


def background(name, command, cwd, env, logs):
    with (logs / (name + '.private.log')).open('ab', buffering=0) as output:
        child = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                 stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
    return {'pid': child.pid, 'started_unix': time.time(), 'command': command}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--stage', type=Path, default=Path('/data/yyy/tracevl-f-input-budget-20261202-003'))
    args = parser.parse_args()
    require(re.fullmatch(r'[a-f0-9]{40}', args.commit), 'exact_commit_required')
    require(Path(PYTHON).is_file() and Path(SOURCE).is_dir(), 'existing_A100_environment_required')
    manifest_name = PROPOSAL / 'bundle-manifest.json'
    manifest_raw = git_bytes(args.commit, manifest_name)
    manifest = json.loads(manifest_raw)
    require(manifest.get('source_only') is True and manifest.get('model_or_data_bytes_included') is False,
            'source_only_bundle_required')
    stage = args.stage.resolve()
    require(stage.parent == Path('/data/yyy') and stage.name.startswith('tracevl-f-input-budget-'),
            'dedicated_A100_stage_required')
    stage.mkdir(parents=True, exist_ok=True)
    binding = {'git_commit': args.commit, 'bundle_manifest_sha256': sha(manifest_raw)}
    binding_path = stage / 'stage-binding.json'
    if binding_path.exists():
        require(json.loads(binding_path.read_bytes()) == binding, 'existing_stage_identity_differs')
    else:
        write_new(binding_path, binding)
    for name, expected in manifest['files'].items():
        relative = Path(name)
        require(not relative.is_absolute() and '..' not in relative.parts
                and relative.parts[0] in ('research_proposals', 'benchmarks'), 'unsafe_bundle_member')
        raw = git_bytes(args.commit, name)
        require(sha(raw) == expected, 'exact_source_bytes_differ')
        destination = stage / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            require(destination.read_bytes() == raw, 'existing_staged_source_changed')
        else:
            destination.write_bytes(raw)
    launch_dir = stage / 'launch'
    launch_dir.mkdir(exist_ok=True)
    if (launch_dir / 'launch.json').is_file():
        print('EXISTING_LAUNCH=' + (launch_dir / 'launch.json').read_text(), flush=True)
        return
    require(not (launch_dir / 'starting.json').exists(), 'inspect_previous_partial_launch_before_restart')
    runtime = stage / PROPOSAL / 'runtime'
    data_code = stage / PROPOSAL / 'data'
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': SOURCE,
           'PYTHONDONTWRITEBYTECODE': '1', 'TOKENIZERS_PARALLELISM': 'false',
           'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
           'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}
    checks = {}
    checks['data_contracts'] = run_check('data-contracts',
        [PYTHON, '-B', '-m', 'unittest', '-q', 'test_prepare_cohort'], data_code, env, launch_dir)
    python_files = [str(stage / name) for name in manifest['files'] if name.endswith('.py')]
    checks['static_F_E9'] = run_check('static-F-E9',
        [PYTHON, '-B', '-m', 'ruff', 'check', '--select', 'F,E9', *python_files], stage, env, launch_dir)
    write_new(launch_dir / 'CPU-checks.json', {'passed': True, **binding, 'checks': checks,
        'runtime_contracts': 'Controller runs its bound contracts once before any model admission',
        'models_executed': False, 'A100_only': True})
    write_new(launch_dir / 'starting.json', {**binding, 'started_unix': time.time(),
        'rule': 'Inspect actual owned processes before recovering an interrupted launch'})
    cohort = background('cohort', [PYTHON, '-B', str(data_code / 'prepare_cohort.py'),
        '--out', str(DATA), '--workers', '4'], data_code, env, launch_dir)
    controller = background('controller', [PYTHON, '-B', str(runtime / 'controller.py'),
        '--root', str(QUALITY), '--binding', str(DATA / 'binding.json'),
        '--manifest', str(DATA / 'manifest.jsonl'), '--media-index', str(DATA / 'media-index.json')],
        runtime, env, launch_dir)
    diagnostic_code = stage / 'benchmarks/official_ovo_next_20261202/inspect_held_sources_a100.py'
    diagnostic_root = Path('/data/yyy/tracevl-runs/official-ovo-held-diagnostic-20261202-001')
    if diagnostic_root.exists():
        diagnostic = {'launched': False, 'reason': 'existing_diagnostic_root_not_restarted'}
    else:
        diagnostic = background('OVO-held-diagnostic', ['/usr/bin/python3', '-B', str(diagnostic_code),
            '--census-root', '/data/yyy/tracevl-runs/official-ovo-source-qualification-20261201-001',
            '--out', str(diagnostic_root), '--decode', '--source-timeout-seconds', '1800'],
            diagnostic_code.parent, env, launch_dir)
    launch = {**binding, 'source_verified': True, 'CPU_checks_passed': True,
        'cohort': cohort, 'controller': controller, 'OVO_diagnostic': diagnostic,
        'quality_root': str(QUALITY), 'data_root': str(DATA), 'new_training': False,
        'status': 'detached_processes_started_not_yet_admitted_or_complete'}
    write_new(launch_dir / 'launch.json', launch)
    probe = "import importlib.metadata,json;names=('moviepy','imageio','imageio-ffmpeg','numpy');v={};\nfor n in names:\n try:v[n]=importlib.metadata.version(n)\n except importlib.metadata.PackageNotFoundError:v[n]=None\nprint(json.dumps(v))"
    with (launch_dir / 'moviepy-availability.private.json').open('wb') as output:
        subprocess.run([PYTHON, '-B', '-c', probe], env=env, stdout=output, stderr=subprocess.DEVNULL,
                       timeout=30, check=False)
    print('F_INPUT_BUDGET_LAUNCH=' + json.dumps(launch), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        message = str(error)
        code = message if re.fullmatch(r'[a-zA-Z0-9_]+', message) else 'see_A100_private_stage_logs'
        print(json.dumps({'launched': False, 'error_type': type(error).__name__, 'hold_code': code}), flush=True)
        sys.exit(1)
