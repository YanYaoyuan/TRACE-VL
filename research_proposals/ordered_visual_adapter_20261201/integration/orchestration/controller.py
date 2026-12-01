"""Finite phase controller for the reviewed frozen F/T/S release; stdlib only.

Root launches this explicitly. It waits for the exact passed probe, then owns
only its own subprocess groups. Logs and model/data details remain A100-private.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback

RELEASE = 'c2559e24575e1d622b9927a4e026388da72442e9be4d45c1575ac5b747ca1669'
PARENT_DIGEST = '0472d53a3e710e5c8e50f4d8ed64f730d33b28e2e8f6a52316006b9df14e9b95'
PYTHON = '/data/yyy/TRACE-VL/.venv/bin/python'
ARMS = ('T', 'S', 'F')
BASE_ENV = {'USE_HUB_KERNELS': 'NO', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
    'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
    'TRACE_WANDB': '0', 'TRACE_SWANLAB': '0', 'WANDB_MODE': 'offline',
    'PYTHONUNBUFFERED': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}


def require(value, code):
    if not value:
        raise ValueError(code)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def validate_probe(receipt, protocol):
    require(receipt.get('protocol') == protocol['probe']['protocol']
        and receipt.get('complete') is True and receipt.get('passed') is True
        and receipt.get('engineering_only') is True and receipt.get('full_pilot_completed') is False
        and receipt.get('full_pilot_eligible') is False and receipt.get('official_quality_score') is False
        and receipt.get('benchmark_questions_read') == 0
        and receipt.get('release_id') == protocol['source_release'] == RELEASE
        and receipt.get('probe_sha256') == protocol['probe']['probe_sha256']
        and receipt.get('parent_parameter_sha256') == protocol['common_parent']['adapter_sha256'] == PARENT_DIGEST
        and receipt.get('same_T_S_initial_parameters') is True,
        'exact_reviewed_v3_probe_pass_required')
    require(set(receipt.get('arms', {})) == set(ARMS), 'all_three_probe_arms_required')
    for arm, proof in receipt['arms'].items():
        require(proof.get('checkpoint_update') == 2 and proof.get('zero_parity', {}).get('passed') is True
            and proof.get('initialization', {}).get('parent_lora_exact') is True
            and proof['initialization'].get('loaded_lora_sha256') == PARENT_DIGEST,
            'probe_initialization_or_zero_parity_differs')
        roundtrip = proof.get('roundtrip', {})
        require(all(roundtrip.get(key) is True for key in ('exact_checkpoint_copy', 'parameters_exact',
            'optimizer_exact', 'RNG_exact', 'teacher_full_vocabulary_exact', 'targets_EOS_exact')),
            'probe_exact_roundtrip_required')
        updates = proof.get('updates', [])
        require([item.get('update') for item in updates] == [1, 2]
            and all(item.get('all_gradients_finite') is True and
                all(math.isfinite(item.get(key, float('nan'))) and item[key] > 0
                    for key in ('lora_gradient_norm', 'lora_delta_norm')) for item in updates),
            'probe_actual_two_QA_updates_required')
        if arm != 'F':
            require(updates[0]['temporal_delta_norms']['temporal.up.weight'] > 0
                and updates[1]['temporal_delta_norms']['temporal.down.weight'] > 0,
                'probe_down_up_movement_required')
    return {'complete': True, 'passed': True, 'probe_sha256': receipt['probe_sha256'],
            'release_id': RELEASE, 'actual_updates_per_arm': 2, 'engineering_only': True}


def command_train(stage, root, arm, engineering=True):
    require(arm in ARMS, 'unknown_training_arm')
    env = {**os.environ, **BASE_ENV, 'TRACE_ORDERED_ROOT': str(root), 'CUDA_VISIBLE_DEVICES': '0,1,2,3'}
    env.pop('TRACE_STOP_AFTER', None)
    if engineering:
        require('engineering' in str(root), 'separate_engineering_root_required')
        env['TRACE_STOP_AFTER'] = '2'
    return ['bash', str(Path(stage) / 'launch_arm.sh'), arm], env


def command_evaluate(stage, root, dataset, arm, shard, protocol=None):
    protocol = protocol or read(Path(__file__).with_name('protocol.json'))
    require(arm in ARMS and dataset in protocol['evaluation']['datasets'] and shard in range(4), 'unknown_eval_population')
    item = protocol['evaluation']['datasets'][dataset]
    env = {**os.environ, **BASE_ENV, 'CUDA_VISIBLE_DEVICES': str(shard), 'PYTHONPATH': str(Path(stage) / 'source/src')}
    args = [PYTHON, '-B', '-m', 'trace_vl.core_vlm.ordered_evaluate', '--ordered-arm', arm,
        '--model', protocol['model'], '--checkpoint', str(Path(root) / 'train' / arm / 'checkpoint-000256'),
        '--common-parent', protocol['parent_checkpoint'], '--manifest', item['manifest'],
        '--out', str(Path(root) / 'eval' / dataset / arm), '--feature-cache', str(Path(root) / 'eval-features'),
        '--media-index', protocol['evaluation']['media_index'], '--shared-eval-root', protocol['evaluation']['shared_eval_root'],
        '--steps', '64', '--pixels', '65536', '--timestamp-policy', 'native-index-fps', '--backend', 'torch',
        '--expected-count', str(item['questions']), '--shards', '4', '--shard', str(shard), '--device', 'cuda:0',
        '--max-new-tokens', '8', '--decode-workers', '2', '--native-check']
    return args, env


def audit_ddp(root, release=RELEASE):
    proof = read(Path(root) / 'training-audit-000002.json')
    require(proof.get('complete') is True and proof.get('passed') is True
        and proof.get('target_update') == 2 and proof.get('source_release') == release
        and proof.get('world_size') == 4 and proof.get('quality_read') is False
        and all(proof.get(key) is True for key in ('same_initial_LoRA', 'T_S_same_initial_adapter',
            'same_complete_schedule', 'same_actual_ID_order'))
        and set(proof.get('arms', {})) == set(ARMS), 'genuine_matched_four_rank_CP2_audit_required')
    keys = ('serialized_parameters_finite', 'full_and_group_digests_verified', 'four_rank_RNG_states_present',
            'four_rank_initial_QA_parity', 'rank_parameter_equality_enforced_by_pinned_checkpoint_writer')
    for arm, result in proof['arms'].items():
        require(result.get('passed') is True and result.get('updates') == 2 and result.get('presentations') == 32
            and all(result.get(key) is True for key in keys)
            and (arm == 'F' or result.get('individual_adapter_movement_verified') is True),
            'one_four_rank_engineering_arm_failed_audit')
    return proof


def verify_stage(stage, protocol):
    release = read(Path(stage) / 'source/ordered-release.json')
    require(release.get('id') == digest({key: value for key, value in release.items() if key != 'id'})
        == protocol['source_release'] == RELEASE, 'frozen_core_release_identity_changed')
    source = Path(stage) / 'source'
    require(set(release['source_files']) == {str(path.relative_to(source)) for path in (source / 'src').rglob('*.py')},
            'frozen_core_source_coverage_changed')
    for name, expected in release['source_files'].items():
        relative = Path(name)
        require(not relative.is_absolute() and '..' not in relative.parts and sha(source / relative) == expected,
                'frozen_core_executed_source_changed')
    require(sha(Path(stage) / 'launch_arm.sh') == protocol['launcher_sha256'], 'reviewed_launcher_changed')
    return release


def verify_assets(protocol):
    for item in protocol['evaluation']['datasets'].values():
        require(sha(item['manifest']) == item['sha256'], 'complete_development_manifest_changed')
    require(sha(protocol['evaluation']['media_index']) == protocol['evaluation']['media_index_sha256'],
            'qualified_development_media_index_changed')


def reusable_checkpoint(root, arm, target):
    folder = Path(root) / 'train' / arm
    path = folder / f'checkpoint-{target:06d}' / 'complete.json'
    if not path.is_file():
        return False
    training, receipt = read(folder / 'run.json'), read(path)
    require(training.get('id') == digest({key: value for key, value in training.items() if key != 'id'})
        and training.get('ordered_release', {}).get('id') == RELEASE
        and training.get('protocol') == 'ordered-visual-balanced-common-parent-train-v1'
        and training.get('config', {}).get('ordered_arm') == arm
        and receipt.get('run') == training['id'] and receipt.get('update') == target
        and bool(receipt.get('files')), 'existing_checkpoint_identity_differs')
    for name, expected in receipt['files'].items():
        relative = Path(name)
        require(not relative.is_absolute() and '..' not in relative.parts
            and sha(path.parent / relative) == expected, 'existing_checkpoint_bytes_differ')
    return True


def await_existing_engineering(root, arm, budget):
    """Root may have started T/S manually; observe completion, never relaunch it."""
    import fcntl
    root = Path(root)
    if reusable_checkpoint(root, arm, 2):
        return True
    manual = root / f'manual-{arm}-launch.json'
    lock_path = root / 'train' / arm / '.train.lock'
    active_lock = False
    if lock_path.is_file():
        with lock_path.open() as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except BlockingIOError:
                active_lock = True
    if not manual.is_file() and not active_lock:
        return False
    deadline = time.monotonic() + budget
    while not reusable_checkpoint(root, arm, 2):
        if time.monotonic() >= deadline:
            raise TimeoutError('existing_manual_engineering_job_did_not_publish_CP2')
        time.sleep(3)
    return True


def gpu_free():
    rows = list(csv.reader(subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,name',
        '--format=csv,noheader,nounits'], text=True, timeout=20).splitlines()))
    require(len(rows) == 4 and {int(row[0]) for row in rows} == {0, 1, 2, 3}
        and all('A100' in row[2] and int(row[1]) >= 30720 for row in rows), 'all_four_A100s_must_be_free')
    require(not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name',
        '--format=csv,noheader'], text=True, timeout=20).strip(), 'unrelated_GPU_compute_active')


def wait_gpu_free():
    deadline = time.monotonic() + 60
    while True:
        try:
            gpu_free()
            return
        except ValueError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(3)


def stop_owned(child):
    if child.poll() is not None:
        return
    try:
        require(os.getpgid(child.pid) == child.pid, 'child_ownership_group_not_confirmed')
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            if child.poll() is None and os.getpgid(child.pid) == child.pid:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=15)
    except ProcessLookupError:
        pass


def run_batch(jobs, budget, logs, stage):
    """Only processes started here may be terminated. Never inspect quality."""
    children = []
    started = time.monotonic()
    try:
        for name, command, env in jobs:
            log = (logs / (name + '.private.log')).open('ab', buffering=0)
            child = subprocess.Popen(command, cwd=stage, env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            children.append((name, child, log))
        while True:
            states = [child.poll() for _name, child, _log in children]
            require(all(code is None or code == 0 for code in states), 'owned_child_failed_see_private_log')
            if all(code == 0 for code in states):
                return
            if time.monotonic() - started >= budget:
                raise TimeoutError('bounded_owned_child_timeout')
            time.sleep(2)
    finally:
        for _name, child, log in children:
            stop_owned(child)
            log.close()


def wait_probe(protocol):
    path = Path(protocol['probe']['receipt'])
    deadline = time.monotonic() + protocol['probe']['wait_seconds']
    while True:
        if path.is_file():
            try:
                receipt = read(path)
            except json.JSONDecodeError:
                receipt = None
            if receipt is not None:
                require(sha(path) == protocol['probe']['receipt_sha256'], 'exact_reviewed_v3_receipt_bytes_changed')
                require(sha(protocol['probe']['source_manifest']) == protocol['probe']['source_manifest_sha256'],
                        'reviewed_v3_probe_source_manifest_changed')
                source_manifest = Path(protocol['probe']['source_manifest'])
                for name, expected in read(source_manifest)['files'].items():
                    require(Path(name).name == name and sha(source_manifest.parent / name) == expected,
                            'reviewed_v3_probe_source_bytes_changed')
                proof = validate_probe(receipt, protocol)
                return {**proof, 'receipt_sha256': sha(path)}
        if time.monotonic() >= deadline:
            raise TimeoutError('reviewed_v3_probe_receipt_wait_exhausted')
        time.sleep(3)


def population_complete(root, dataset, arm, protocol):
    folder = Path(root) / 'eval' / dataset / arm
    item = protocol['evaluation']['datasets'][dataset]
    run_path = folder / 'run.json'
    if not run_path.is_file():
        return False
    run = read(run_path)
    require(run.get('protocol') == 'ordered-visual-capped-development-eval-v1'
        and run.get('manifest_sha256') == item['sha256'] and run.get('release', {}).get('id') == RELEASE
        and run.get('config', {}).get('ordered_arm') == arm, 'evaluation_population_identity_changed')
    ids = run.get('ids', [])
    require(len(ids) == len(set(ids)) == item['questions'], 'full_fixed_population_IDs_required')
    expected = {hashlib.sha256(value.encode()).hexdigest() + '.json' for value in ids}
    actual = {path.name for path in (folder / 'questions').glob('*.json')}
    require(actual <= expected, 'unexpected_evaluation_question_files')
    return actual == expected


def audit_command(stage, root, target):
    env = {**os.environ, **BASE_ENV, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': str(Path(stage) / 'source/src')}
    path = Path(root) / f'training-audit-{target:06d}.json'
    return [PYTHON, '-B', str(Path(__file__).with_name('audit_training.py')), '--stage', str(stage),
        '--root', str(root), '--target', str(target), '--out', str(path)], env


def main():
    import fcntl
    os.umask(0o077)
    def stop_requested(_signal, _frame):
        raise KeyboardInterrupt('controller_stop_requested')
    signal.signal(signal.SIGTERM, stop_requested)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--engineering-root', type=Path)
    args = parser.parse_args()
    package = Path(__file__).resolve().parent
    protocol = read(package / 'protocol.json')
    manifest = read(package / 'source-manifest.json')
    for name, expected in manifest['files'].items():
        require(sha(package / name) == expected, 'orchestration_source_changed')
    stage = Path(protocol['stage'])
    root = (args.root or Path(protocol['quality_root'])).resolve()
    engineering = (args.engineering_root or Path(protocol['engineering_root'])).resolve()
    require('engineering' in str(engineering) and not root.is_relative_to(engineering)
        and not engineering.is_relative_to(root) and root != stage and not stage.is_relative_to(root),
        'separate_fresh_engineering_and_quality_roots_required')
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / '.controller.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    logs = root / 'private-controller-logs'
    logs.mkdir(exist_ok=True)
    binding = {'protocol_sha256': sha(package / 'protocol.json'), 'source_manifest_sha256': sha(package / 'source-manifest.json'),
        'source_release': RELEASE, 'stage': str(stage), 'root': str(root), 'engineering_root': str(engineering)}
    binding_path = root / 'controller-binding.json'
    if binding_path.exists():
        require(read(binding_path) == binding, 'controller_binding_changed')
    else:
        write(binding_path, binding)
    def status(phase, **extra):
        value = {'phase': phase, 'updated_unix': time.time(), 'source_release': RELEASE,
                 'partial_quality_read': False, **extra}
        write(root / 'controller-status.json', value)
        print(json.dumps(value), flush=True)
    try:
        verify_stage(stage, protocol)
        verify_assets(protocol)
        status('waiting-reviewed-v3-probe')
        probe = wait_probe(protocol)
        write(root / 'reviewed-probe-binding.json', probe)
        engineering.mkdir(parents=True, exist_ok=True)
        for arm in ARMS:
            status('DDP-two-update-engineering', arm=arm)
            if await_existing_engineering(engineering, arm, protocol['timeouts']['DDP_arm_seconds']):
                status('reused-complete-DDP-CP2-before-all-arm-audit', arm=arm)
                continue
            wait_gpu_free()
            command, env = command_train(stage, engineering, arm, engineering=True)
            run_batch([(f'DDP-engineering-{arm}', command, env)], protocol['timeouts']['DDP_arm_seconds'], logs, stage)
        command, env = audit_command(stage, engineering, 2)
        run_batch([('DDP-CPU-audit', command, env)], protocol['timeouts']['CPU_audit_seconds'], logs, stage)
        flow = audit_ddp(engineering)
        require(flow.get('audit_source_sha256') == sha(package / 'audit_training.py'), 'actual_DDP_auditor_source_changed')
        write(root / 'DDP-engineering-binding.json', {'audit_sha256': sha(engineering / 'training-audit-000002.json'),
            'passed': True, 'source_release': RELEASE})
        for arm in ARMS:
            status('full-matched-training', arm=arm, target_update=256)
            if reusable_checkpoint(root, arm, 256):
                continue
            wait_gpu_free()
            command, env = command_train(stage, root, arm, engineering=False)
            run_batch([(f'full-training-{arm}', command, env)], protocol['timeouts']['full_arm_seconds'], logs, stage)
        command, env = audit_command(stage, root, 256)
        run_batch([('full-training-CPU-audit', command, env)], protocol['timeouts']['CPU_audit_seconds'], logs, stage)
        full_audit = read(root / 'training-audit-000256.json')
        require(full_audit.get('passed') is True and full_audit.get('target_update') == 256
            and full_audit.get('source_release') == RELEASE, 'all_three_final256_models_must_pass_audit')
        for dataset in protocol['evaluation']['datasets']:
            for arm in ARMS:
                status('whole-development-evaluation', dataset=dataset, arm=arm)
                if population_complete(root, dataset, arm, protocol):
                    continue
                wait_gpu_free()
                jobs = [(f'eval-{dataset}-{arm}-{shard}', *command_evaluate(stage, root, dataset, arm, shard, protocol))
                        for shard in range(4)]
                run_batch(jobs, protocol['timeouts']['evaluation_batch_seconds'], logs, stage)
                require(population_complete(root, dataset, arm, protocol), 'whole_population_evaluation_incomplete')
        require(all(population_complete(root, dataset, arm, protocol)
            for dataset in protocol['evaluation']['datasets'] for arm in ARMS), 'all_six_populations_required')
        status('complete-six-populations-before-any-quality-report')
        for dataset in protocol['evaluation']['datasets']:
            for arm in ARMS:
                command, env = command_evaluate(stage, root, dataset, arm, 0, protocol)
                env['CUDA_VISIBLE_DEVICES'] = ''
                run_batch([(f'final-report-{dataset}-{arm}', command + ['--report-only'], env)],
                    protocol['timeouts']['CPU_audit_seconds'], logs, stage)
        analysis = package / 'final_analysis.py'
        require(analysis.is_file(), 'frozen_final_analysis_source_required')
        command = [PYTHON, '-B', str(analysis), '--root', str(root), '--protocol', str(package / 'protocol.json'),
                   '--out', str(root / 'final-report.json')]
        env = {**os.environ, **BASE_ENV, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': str(stage / 'source/src')}
        if (root / 'final-report.json').is_file():
            final = read(root / 'final-report.json')
            require(final.get('complete') is True and final.get('release_id') == RELEASE
                and final.get('script_sha256') == sha(analysis)
                and final.get('protocol_sha256') == sha(package / 'protocol.json')
                and final.get('all_six_complete_before_quality') is True, 'existing_final_report_identity_differs')
        else:
            run_batch([('final-paired-analysis', command, env)], protocol['timeouts']['CPU_audit_seconds'], logs, stage)
        status('complete', all_three_CP256=True, all_six_full_development_populations=True,
               final_report_sha256=sha(root / 'final-report.json'))
    except BaseException as error:
        (logs / 'controller-error.private.txt').write_text(traceback.format_exc())
        status('held-or-failed', error_type=type(error).__name__, private_log_written=True)
        raise


if __name__ == '__main__':
    main()
