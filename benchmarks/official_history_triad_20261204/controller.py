"""Finite fixed-weight full/compressed/recent history-triad queue."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import traceback

PACKAGE = 'official_history_triad_20261204'
REPO = Path('/data/yyy/TRACE-VL')
MODEL_PYTHON = '/data/yyy/TRACE-VL/.venv/bin/python'
STAGE = Path('/data/yyy/tracevl-official-history-triad-20261204-001')
OUT = Path('/data/yyy/tracevl-runs/official-history-triad-20261204-001')
GG_OUT = Path('/data/yyy/tracevl-runs/official-grid-read-control-20261204-001')
GG_STAGE = Path('/data/yyy/tracevl-official-grid-read-control-20261204-001')
GG_MANIFEST_SHA = '7e98ca0ada16dc4fe1ae9870a474511acb118c1dc362322e995c4c142637cf54'
GG_PROTOCOL_SHA = '50ae7854d9218b4c6658ca6b655cb9f2abd5a81ad9c8021d6a6082c3dcc26547'
SUBJECTS = {'full': 'grid_full_timed', 'recent': 'grid_recent'}
OLD_OUT = Path('/data/yyy/tracevl-runs/official-full-evaluation-20261203-001')
OLD_SUBJECTS = ('full_full', 'grid_full', 'original4b_full')
MANIFEST = OLD_OUT / 'input-composition/inputs.private.json'
MANIFEST_SHA = '8329fb89bc6557deda64a620fd0a4a1c41c8a5540777387fb12dea8f6b4c7b75'
COMPLETION_SHA = 'dc53acc0536c96c59e8f9fb820cf1f10cb33ff6e23a5d106e44104644879beb7'
SCORE_SHA = 'dab472b70e436a1a987aca1878cbf628fb494ae6324c05fd2d69e2bbfc65f44b'
AUDIT = Path('/data/yyy/tracevl-runs/official-decode-deadline-20261204-001/final-audit-20261204.json')
AUDIT_SHA = 'c73ac23cf51772633caabbc06cc0eb064515e95751153869df922afd0bdf6abe'
ADAPTER = Path('/data/yyy/tracevl-official-protocol-prep-20261201-001/source/ovo')
ANNOTATION = Path('/nas-data/vlm/data/OVO_Bench/ovo_bench_new.json')
ADAPTER_SHA = '3a5d0d6a3ec3a74a054873a3983bb94531fe2bc726e7ea27735cc43d1bae266f'
ANNOTATION_SHA = 'dc4a90daf26764dc8ab8b228ea4af864ba2ea50c2833ead8c9af6573f78ccf97'
TRAIN_DESCRIPTOR = Path('/data/yyy/tracevl-runs/official-full-history-admission-control-20261203-001/TRAIN-input/descriptor.json')
TRIAD_RUN_POLICY = 'official-fixed-grid256-history-triad-raw3035-v1'


def need(value, code):
    if not value:
        raise ValueError(code)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write(path, value, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, indent=2, allow_nan=False) + '\n'
    if immutable:
        if path.exists():
            need(path.read_text() == raw, 'immutable_supplement_bytes_changed')
        else:
            with path.open('x') as handle:
                handle.write(raw)
    else:
        temporary = path.with_name(path.name + '.partial')
        temporary.write_text(raw)
        temporary.replace(path)


def old_snapshot():
    """Hashes+run identities only; do not inspect partial new quality."""
    need(sha(OLD_OUT / 'export/pipeline-completion.json') == COMPLETION_SHA
         and sha(OLD_OUT / 'complete-score.json') == SCORE_SHA and sha(AUDIT) == AUDIT_SHA
         and sha(MANIFEST) == MANIFEST_SHA, 'completed_old_study_evidence_changed')
    completion, audit = read(OLD_OUT / 'export/pipeline-completion.json'), read(AUDIT)
    need(completion.get('complete') is True and completion.get('passed') is True
         and completion.get('decision_counts') == {subject: 3035 for subject in OLD_SUBJECTS}
         and audit.get('complete') is True and audit.get('passed') is True
         and audit.get('all_9105_raw_bindings_and_generation_valid') is True
         and audit.get('pipeline_receipt_sha256') == COMPLETION_SHA and audit.get('score_report_sha256') == SCORE_SHA,
         'all_old9105_complete_and_audited_required')
    manifest = read(MANIFEST)
    ids = [entry['decision_id'] for entry in manifest['descriptors']]
    need(manifest.get('complete') is True and len(ids) == len(set(ids)) == 3035, 'same_complete3035_inputs_required')
    expected = {hashlib.sha256(key.encode()).hexdigest() + '.json' for key in ids}
    result = {'old_completion_sha256': COMPLETION_SHA, 'old_score_sha256': SCORE_SHA,
              'old_final_audit_sha256': AUDIT_SHA, 'input_manifest_sha256': MANIFEST_SHA, 'subjects': {}}
    for subject in OLD_SUBJECTS:
        folder = OLD_OUT / subject
        run = read(folder / 'run.json')
        need(run.get('subject') == subject and run.get('ids') == ids
             and run.get('input_manifest_sha256') == MANIFEST_SHA
             and run.get('id') == digest({key: value for key, value in run.items() if key != 'id'})
             and {path.name for path in (folder / 'questions').glob('*.json')} == expected,
             'old_complete_subject_identity_or_coverage_changed')
        result['subjects'][subject] = {'run_sha256': sha(folder / 'run.json'),
            'units': {name: sha(folder / 'questions' / name) for name in sorted(expected)}}
    return result


def validate_old_snapshot(value):
    need(old_snapshot() == value, 'old_three_runs_or9105_raw_predictions_changed')


def GG_ready():
    path = GG_OUT / 'export/completion.json'
    if not path.is_file():
        live = GG_OUT / 'status.json'
        need(not live.is_file() or read(live).get('phase') != 'held', 'existing_GG_held_requires_root_review_no_takeover')
        return False
    value = read(path)
    need(value.get('complete') is True and value.get('passed') is True and value.get('old9105_unchanged') is True
         and value.get('package_sha256') == GG_MANIFEST_SHA and value.get('protocol_sha256') == GG_PROTOCOL_SHA
         and sha(GG_OUT / 'final-report.json') == value.get('final_report_sha256'),
         'completed_frozen_GG_receipt_required')
    return True


def snapshot_baselines():
    need(GG_ready(), 'GG_must_complete_before_triad_model_phases')
    package = GG_STAGE / 'benchmarks/official_grid_read_control_20261204'
    need(sha(package / 'source-manifest.json') == GG_MANIFEST_SHA
         and sha(package / 'protocol.json') == GG_PROTOCOL_SHA, 'exact_frozen_GG_source_required')
    original = old_snapshot()
    folder = GG_OUT / 'grid_grid'
    run = read(folder / 'run.json')
    ids = [entry['decision_id'] for entry in read(MANIFEST)['descriptors']]
    names = {hashlib.sha256(key.encode()).hexdigest() + '.json' for key in ids}
    need(run.get('id') == digest({key: value for key, value in run.items() if key != 'id'})
         and run.get('subject') == 'grid_grid' and run.get('package_sha256') == GG_MANIFEST_SHA
         and run.get('protocol_sha256') == GG_PROTOCOL_SHA and run.get('input_manifest_sha256') == MANIFEST_SHA
         and run.get('ids') == ids and {path.name for path in (folder / 'questions').glob('*.json')} == names,
         'complete_immutable_GG3035_required')
    return {'old9105': original, 'GG': {'completion_sha256': sha(GG_OUT / 'export/completion.json'),
        'final_report_sha256': sha(GG_OUT / 'final-report.json'), 'run_sha256': sha(folder / 'run.json'),
        'units': {name: sha(folder / 'questions' / name) for name in sorted(names)}}}


def validate_snapshot(value):
    need(snapshot_baselines() == value, 'old9105_or_GG3035_raw_or_reports_changed')


def validate_admission(value, package_sha, protocol_sha, arm):
    need(value.get('complete') is True and value.get('passed') is True and value.get('engineering_only') is True
         and value.get('arm') == arm and value.get('subject') == SUBJECTS[arm]
         and value.get('package_sha256') == package_sha
         and value.get('protocol_sha256') == protocol_sha and value.get('fresh_cache_events') == 13
         and value.get('A_B_A_isolation_exact') is True and len(value.get('cases', [])) == 4
         and all(case.get('passed') is True for case in value['cases'])
         and value.get('benchmark_questions_read') == 0 and value.get('quality_scored') is False,
         'actual_arm13_cache_TRAIN_admission_required')


def gpu_snapshot(devices, apps):
    rows = [row.split(',') for row in devices.splitlines() if row.strip()]
    return {'idle': len(rows) == 4 and {int(row[0]) for row in rows} == {0, 1, 2, 3}
            and all(int(row[1]) >= 30720 and 'A100' in row[2] for row in rows) and not apps.strip(),
            'unowned_processes_stopped': 0}


def frozen_pipeline():
    # Reuse the actual completed pipeline's source-bound environment policy,
    # rather than adding any new CPU/backend/compiler knobs for this control.
    package = Path('/data/yyy/tracevl-official-full-evaluation-20261203-001/benchmarks/official_full_eval_pipeline_20261203')
    manifest = package / 'source-manifest.json'
    need(sha(manifest) == 'd58168e5ae25f3125dc5369c9df130071e0384b685772fb9453b8a0014fbdad0',
         'completed_pipeline_environment_manifest_changed')
    source = package / 'pipeline.py'
    need(sha(source) == read(manifest)['files']['pipeline.py'], 'completed_pipeline_environment_source_changed')
    spec = importlib.util.spec_from_file_location('grid_control_frozen_environment', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clean_env(gpu=None):
    return frozen_pipeline().clean_env(gpu)


def stop_owned(child, pgid):
    return frozen_pipeline().stop_owned(child, pgid)


def worker(args):
    from triad_common import authenticate
    package = Path(__file__).resolve().parent
    protocol_path = package / 'protocol.json'
    protocol, package_sha = authenticate(protocol_path)
    binding = read(args.stage / 'stage-binding.json')
    need(binding.get('git_commit') == args.commit and binding.get('package_manifest_sha256') == package_sha,
         'exact_triad_stage_binding_required')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = (out / '.controller.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    logs = out / 'private/logs'
    logs.mkdir(parents=True, exist_ok=True)
    baseline_path = out / 'private/baseline-hashes.json'
    def publish(phase, **extra):
        value = {'phase': phase, 'unix': time.time(), 'pid': os.getpid(), 'git_commit': args.commit,
                 'posthoc_supplemental_control': True, 'partial_triad_quality_read': False,
                 'new_training': False, 'unowned_processes_stopped': 0, **extra}
        write(out / 'status.json', value)
        print(json.dumps(value), flush=True)
    def interrupted(_signal, _frame):
        raise KeyboardInterrupt('owned_triad_controller_stop_requested')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    def run(name, commands, timeout, *, gpu=False):
        children, began = [], time.monotonic()
        heartbeat = began
        try:
            for index, command in enumerate(commands):
                handle = (logs / (name + '-' + str(index) + '.private.log')).open('ab', buffering=0)
                child = subprocess.Popen(command, cwd=package, env=clean_env(index if gpu else None),
                    stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
                children.append((child, child.pid, handle))
            publish(name, child_pids=[child.pid for child, _pgid, _handle in children], running=True)
            while True:
                codes = [child.poll() for child, _pgid, _handle in children]
                need(all(code in (None, 0) for code in codes), 'owned_triad_phase_failed_see_private_log')
                if all(code == 0 for code in codes):
                    break
                need(time.monotonic() - began < timeout, 'bounded_triad_phase_timeout')
                if time.monotonic() - heartbeat >= 30:
                    counts = {subject: len(list((out / subject / 'questions').glob('*.json'))) for subject in SUBJECTS.values()}
                    publish(name, child_pids=[child.pid for child, _pgid, _handle in children], child_exit_codes=codes,
                            running=True, elapsed_seconds=time.monotonic() - began, completed=counts)
                    heartbeat = time.monotonic()
                time.sleep(1)
            publish(name + '-complete', running=False, wall_seconds=time.monotonic() - began)
        finally:
            for child, pgid, handle in children:
                stop_owned(child, pgid)
                handle.close()
    def wait_idle():
        deadline = time.monotonic() + 3600
        while True:
            devices = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,name', '--format=csv,noheader,nounits'], text=True, timeout=20)
            apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True, timeout=20)
            value = gpu_snapshot(devices, apps)
            if value['idle']:
                return
            publish('waiting-four-idle-A100s', **value)
            need(time.monotonic() < deadline, 'bounded_idle_GPU_wait_exhausted')
            time.sleep(5)
    try:
        cpu_path = out / 'CPU-contracts.json'
        expected_tests = read(package / 'source-manifest.json')['authored_CPU_contracts']
        if not cpu_path.exists():
            run('A100-CPU-contracts', [[MODEL_PYTHON, '-B', '-m', 'unittest', '-q',
                'test_controller', 'test_runtime', 'test_statistics']], 600)
            log = (logs / 'A100-CPU-contracts-0.private.log').read_text()
            count = re.findall(r'\bRan (\d+) tests? in\b', log)
            need(count == [str(expected_tests)] and re.search(r'(?m)^OK\s*$', log), 'all_authored_A100_CPU_contracts_required')
            write(cpu_path, {'passed': True, 'tests': expected_tests, 'package_sha256': package_sha,
                  'log_sha256': sha(logs / 'A100-CPU-contracts-0.private.log')}, immutable=True)
        cpu = read(cpu_path)
        need(cpu.get('passed') is True and cpu.get('tests') == expected_tests and cpu.get('package_sha256') == package_sha
             and cpu.get('log_sha256') == sha(logs / 'A100-CPU-contracts-0.private.log'), 'existing_CPU_contract_proof_changed')
        # CPU engineering may run while GG is active; no triad model may
        # contend with it or consume any partial GG quality.
        deadline = time.monotonic() + 7200
        while not GG_ready():
            publish('waiting-complete-frozen-GG-no-partial-quality')
            need(time.monotonic() < deadline, 'bounded_GG_completion_wait_exhausted')
            time.sleep(10)
        baseline = read(baseline_path) if baseline_path.exists() else snapshot_baselines()
        validate_snapshot(baseline)
        write(baseline_path, baseline, immutable=True)
        for arm in protocol['arms']:
            admission_path = out / 'TRAIN-admission' / arm / 'admission-receipt.json'
            if not admission_path.exists():
                wait_idle()
                run('TRAIN13-cache-' + arm, [[MODEL_PYTHON, '-B', str(package / 'admit.py'),
                    '--protocol', str(protocol_path), '--arm', arm, '--descriptor', str(TRAIN_DESCRIPTOR),
                    '--constants', str(ADAPTER / 'upstream/constant.py'), '--out', str(admission_path.parent)]], 3600, gpu=True)
            validate_admission(read(admission_path), package_sha, sha(protocol_path), arm)
        for arm in protocol['arms']:
            admission_path = out / 'TRAIN-admission' / arm / 'admission-receipt.json'
            base = [MODEL_PYTHON, '-B', str(package / 'run_benchmark.py'), '--protocol', str(protocol_path),
                '--arm', arm, '--admission', str(admission_path), '--admission-sha256', sha(admission_path),
                '--out', str(out / SUBJECTS[arm]), '--baseline-snapshot', str(baseline_path),
                '--feature-cache', str(OLD_OUT / 'features'), '--shards', '4']
            run('prepublish-' + arm, [base + ['--publish-only', '--shard', '0']], 300)
            wait_idle()
            run('triad3035-warm-' + arm, [base + ['--shard', str(index), '--device', 'cuda:0'] for index in range(4)],
                protocol['formal_arm_timeout_seconds'], gpu=True)
        validate_snapshot(baseline)
        run('complete-triad-score-table-and-paired-bootstrap', [[MODEL_PYTHON, '-B', str(package / 'score_complete.py'),
            '--protocol', str(protocol_path), '--root', str(out), '--out', str(out / 'final-report.json')]], 1800)
        validate_snapshot(baseline)
        report = read(out / 'final-report.json')
        need(report.get('complete') is True and report.get('decisions_per_arm') == 3035
             and report.get('exact_source_byte_clusters') == 642 and report.get('sources') == 644
             and report.get('all_three_complete_before_quality') is True, 'complete_triad_report_required')
        write(out / 'export/completion.json', {'complete': True, 'passed': True, 'package_sha256': package_sha,
              'protocol_sha256': sha(protocol_path), 'baseline_snapshot_sha256': sha(baseline_path),
              'old9105_and_GG3035_unchanged': True, 'final_report_sha256': sha(out / 'final-report.json'),
              'new_decisions': {subject: 3035 for subject in SUBJECTS.values()},
              'new_training': False, 'posthoc_supplemental_control': True}, immutable=True)
        publish('complete', passed=True, receipt_sha256=sha(out / 'export/completion.json'))
    except BaseException as error:
        (out / 'private/controller-error.txt').write_text(traceback.format_exc())
        code = str(error) if type(error) is ValueError and re.fullmatch(r'[A-Za-z0-9_]+', str(error)) else 'inspect_private_triad_logs'
        publish('held', passed=False, hold_code=code, error_type=type(error).__name__)
        raise


def stage(args):
    need(re.fullmatch(r'[a-f0-9]{40}', args.commit), 'exact_commit_required')
    root = Path('benchmarks') / PACKAGE
    def git(name):
        return subprocess.check_output(['git', '-C', str(REPO), 'show', args.commit + ':' + str(root / name)], timeout=60)
    raw = git('source-manifest.json')
    manifest = json.loads(raw)
    need(manifest.get('source_only') is True, 'source_only_supplement_required')
    members = {'source-manifest.json': raw}
    for name, expected in manifest['files'].items():
        need(Path(name).name == name, 'safe_supplement_member_required')
        data = git(name)
        need(hashlib.sha256(data).hexdigest() == expected, 'committed_supplement_source_hash_differs')
        members[name] = data
    need(Path(__file__).read_bytes() == members['controller.py'], 'exact_committed_controller_bytes_required')
    args.stage = args.stage.resolve()
    args.out = args.out.resolve()
    need(args.stage.parent == Path('/data/yyy') and args.out.parent == Path('/data/yyy/tracevl-runs'), 'dedicated_supplement_roots_required')
    args.stage.mkdir(parents=True, exist_ok=True)
    with (args.stage / '.stage.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = {'git_commit': args.commit, 'package_manifest_sha256': hashlib.sha256(raw).hexdigest(),
                   'stage': str(args.stage), 'out': str(args.out)}
        write(args.stage / 'stage-binding.json', binding, immutable=True)
        folder = args.stage / 'benchmarks' / PACKAGE
        folder.mkdir(parents=True, exist_ok=True)
        for name, data in members.items():
            path = folder / name
            if path.exists():
                need(path.read_bytes() == data, 'existing_staged_supplement_differs')
            else:
                with path.open('xb') as handle:
                    handle.write(data)
        launch = args.stage / 'launch'
        launch.mkdir(exist_ok=True)
        if (launch / 'launched.json').exists():
            print('EXISTING_HISTORY_TRIAD_LAUNCH=' + (launch / 'launched.json').read_text(), flush=True)
            return
        need(not (launch / 'starting.json').exists(), 'prior_partial_history_triad_launch_requires_review')
        write(launch / 'starting.json', {**binding, 'unix': time.time()}, immutable=True)
        with (launch / 'controller.private.log').open('ab', buffering=0) as log:
            child = subprocess.Popen([MODEL_PYTHON, '-B', str(folder / 'controller.py'), '--_worker', '--commit', args.commit,
                '--stage', str(args.stage), '--out', str(args.out)], cwd=folder, env=clean_env(),
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        value = {**binding, 'pid': child.pid, 'started_unix': time.time(), 'status': 'detached_not_yet_admitted_or_complete'}
        write(launch / 'launched.json', value, immutable=True)
        print('HISTORY_TRIAD_LAUNCH=' + json.dumps(value), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--stage', type=Path, default=STAGE)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--_worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.umask(0o077)
    worker(args) if args._worker else stage(args)
