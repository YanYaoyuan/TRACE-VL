"""Finite paired native-core training on shared A100s; stop only owned groups."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import traceback

REPO = Path('/data/yyy/TRACE-VL')
REPO_PACKAGE = Path('research_proposals/protected_state_core_20261205')
STAGE = Path('/data/yyy/tracevl-protected-state-core-20261205-003')
OUT = Path('/data/yyy/tracevl-runs/protected-state-core-20261205-003')
PYTHON = '/data/yyy/TRACE-VL/.venv/bin/python'
ARMS = ('capacity', 'protected')
ENV = {'USE_HUB_KERNELS': 'NO', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
       'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
       'OPENBLAS_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1',
       'WANDB_MODE': 'offline', 'TRACE_WANDB': '0', 'TRACE_SWANLAB': '0',
       'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}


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
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, indent=2, allow_nan=False) + '\n'
    if immutable:
        if path.exists():
            need(path.read_text() == raw, 'immutable_owned_receipt_changed')
        else:
            with path.open('x') as handle:
                handle.write(raw)
    else:
        temporary = path.with_name(path.name + '.partial'); temporary.write_text(raw); temporary.replace(path)


def verify_package(package):
    package = Path(package); manifest = read(package / 'bundle-manifest.json')
    need(manifest.get('source_only') is True and manifest.get('files'), 'new_source_only_bundle_required')
    for name, expected in manifest['files'].items():
        relative = Path(name)
        need(not relative.is_absolute() and '..' not in relative.parts and sha(package / relative) == expected,
             'source_bundle_member_changed')
    return sha(package / 'bundle-manifest.json')


def verify_assets(protocol):
    need(protocol.get('protocol') == 'protected-state-paired-joint-QA-v1' and protocol.get('arms') == list(ARMS), 'fixed_new_protocol_required')
    training = protocol['training']
    for path, pin in (('manifest', 'manifest_sha256'), ('media_index', 'media_index_sha256')):
        need(sha(training[path]) == training[pin], 'qualified_balanced4096_TRAIN_asset_changed')
    need(sha(protocol['backend_contract']) == protocol['backend_contract_sha256'], 'external_backend_contract_changed')
    backend = read(protocol['backend_contract'])
    need(backend.get('schema') == 'protected-state-backend-v1' and backend.get('selected_layers') == [24, 25, 26], 'inspected_native_backend_binding_required')
    for entry in backend['sources'].values():
        need(sha(entry['path']) == entry['sha256'], 'actual_native_backend_source_changed')
    parent = read(Path(training['init_checkpoint']) / 'complete.json')
    need(sha(Path(training['init_checkpoint']) / 'complete.json') == training['parent_complete_sha256']
         and parent['run'] == training['parent_run'] and parent['update'] == 256
         and parent['adapter_sha256'] == training['parent_parameter_sha256'], 'exact_grid256_parent_required')
    release = read(protocol['model_release'])
    need(isinstance(release.get('id'), str) and release['id'], 'explicit_protected_state_model_release_required')
    need(training['updates'] == 256 and training['global_batch'] == 16 and training['accumulation'] == 4
         and training['microbatch_size'] == 1 and training['memory_cap_gib'] == 13
         and training['fresh_optimizer'] is True and training['gradient_checkpointing'] is True,
         'frozen_shared_GPU_recipe_required')
    return release


def clean_env(protocol, devices=''):
    value = {key: item for key, item in os.environ.items() if key not in ('PYTHONPATH', 'VIRTUAL_ENV', 'CUDA_VISIBLE_DEVICES')}
    value.update(ENV); value['CUDA_VISIBLE_DEVICES'] = devices
    value['PYTHONPATH'] = str(Path(protocol['source_root']) / 'src')
    return value


def shared_capacity(protocol, *, first_only=False):
    rows = [row.split(',') for row in subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,name',
        '--format=csv,noheader,nounits'], text=True, timeout=20).splitlines() if row.strip()]
    need(len(rows) == 4 and {int(row[0]) for row in rows} == {0, 1, 2, 3} and all('A100' in row[2] for row in rows), 'four_inspected_A100s_required')
    selected = [row for row in rows if int(row[0]) == 0] if first_only else rows
    need(all(int(row[1]) >= protocol['resources']['minimum_free_MiB_each_before_owned_phase'] for row in selected),
         'shared_GPU_capacity_insufficient_no_other_process_will_be_stopped')
    return {'free_MiB': {row[0].strip(): int(row[1]) for row in rows}, 'idle_required': False,
            'per_rank_torch_cap_GiB': 13, 'unrelated_processes_stopped': 0}


def checkpoint(root, arm, update):
    folder = Path(root) / 'train' / arm; marker = folder / f'checkpoint-{update:06d}/complete.json'
    if not marker.exists():
        return None
    run, receipt = read(folder / 'run.json'), read(marker)
    need(run.get('protocol') == 'protected-state-joint-qa-v1' and run.get('protected_state_arm') == arm
         and receipt.get('run') == run.get('id') and receipt.get('update') == update and receipt.get('files'), 'new_checkpoint_run_or_update_misbinding')
    for name, expected in receipt['files'].items():
        relative = Path(name)
        need(not relative.is_absolute() and '..' not in relative.parts and sha(marker.parent / relative) == expected, 'owned_checkpoint_file_changed')
    return {'run': run, 'receipt': receipt, 'complete_sha256': sha(marker)}


def paired_audit(protocol, root, target, release_id):
    items = {arm: checkpoint(root, arm, target) for arm in ARMS}
    need(all(items.values()), 'both_complete_paired_checkpoints_required')
    schedules = {item['run']['protected_state_schedule_sha256'] for item in items.values()}
    need(len(schedules) == 1, 'same_4096_TRAIN_schedule_required')
    result = {'complete': True, 'passed': True, 'target_update': target, 'release_id': release_id,
              'same_complete_schedule': True, 'new_optimizers': True, 'quality_read': False, 'arms': {}}
    actual_orders = {}
    for arm, item in items.items():
        run = item['run']; initial = read(Path(root) / 'train' / arm / 'initialization.json')
        need(run['protected_state_release']['id'] == release_id and initial.get('parent_lora_exact') is True
             and initial.get('gates_zero') is True and initial.get('fresh_optimizer') is True,
             'matched_parent_exact_zero_gates_and_new_optimizer_required')
        folder = Path(root) / 'train' / arm
        metrics = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines() if line]
        need([entry['update'] for entry in metrics] == list(range(1, target + 1))
             and all(entry['effective_batch_size'] == 16 and entry['microbatch_size'] == 1
                 and len(entry['question_ids_by_rank']) == 4 and all(len(ids) == 4 for ids in entry['question_ids_by_rank'])
                 and entry['peak_allocated_gib_max'] <= 13 and entry['peak_reserved_gib_max'] <= 13 for entry in metrics),
             'actual_four_rank_updates_and_13GiB_cap_required')
        actual_orders[arm] = [entry['question_ids_by_rank'] for entry in metrics]
        for rank in range(4):
            parity = read(folder / ('native-parity-rank' + str(rank) + '.json'))
            need(parity.get('passed') is True and all(parity.get(key) is True for key in ('prefix_embeddings_exact',
                'MRoPE_exact', 'teacher_all_vocab_exact', 'targets_EOS_exact', 'raw8_exact', 'first_all_vocab_exact')),
                'all_four_rank_native_zero_parity_required')
        result['arms'][arm] = {'complete_sha256': item['complete_sha256'], 'run_id': run['id'],
            'parameter_sha256': item['receipt']['adapter_sha256'], 'update': target,
            'schedule_sha256': next(iter(schedules))}
    need(actual_orders['capacity'] == actual_orders['protected'], 'paired_actual_TRAIN_order_differs')
    result['same_actual_ID_order'] = True
    return result


def validate_probe(value, release_id):
    need(value.get('complete') is True and value.get('passed') is True and value.get('engineering_only') is True
         and value.get('protocol') == 'protected-state-two-QA-engineering-v1' and value.get('release_id') == release_id
         and value.get('actual_updates_per_arm') == 2 and set(value.get('arms', {})) == set(ARMS), 'both_real_TRAIN_two_update_probe_required')
    for item in value['arms'].values():
        need(item.get('passed') is True and item.get('native_zero_exact') is True
             and item.get('internal_cached_parity', {}).get('passed') is True
             and all(item.get('roundtrip', {}).get(name) is True for name in ('parameters_exact', 'optimizer_exact', 'RNG_exact',
                 'teacher_all_vocab_exact', 'targets_EOS_exact', 'raw8_first_all_vocab_exact')),
             'native_zero_cached_and_checkpoint_roundtrip_required')
        need(len(item.get('updates', [])) == 2 and all(entry.get('all_gradients_finite') is True
             and all(type(entry.get(key)) in (int, float) and math.isfinite(entry[key]) and entry[key] > 0
                 for key in ('lora_gradient_norm', 'protected_state_gradient_norm', 'lora_delta_norm', 'protected_state_delta_norm'))
             for entry in item['updates']), 'two_real_nonzero_finite_LM_and_gate_updates_required')


def reuse_CPU_proof(protocol, package, bundle_sha):
    pin = protocol['CPU_contracts']['reuse']
    if not Path(pin['receipt']).exists():
        return None
    need(sha(pin['source_binding']) == pin['source_binding_sha256'] and sha(pin['log']) == pin['log_sha256'],
         'existing_CPU_proof_source_or_log_changed')
    binding, receipt = read(pin['source_binding']), read(pin['receipt'])
    expected = {'model/src/trace_vl/__init__.py', 'model/src/trace_vl/core_vlm/__init__.py',
        'model/src/trace_vl/core_vlm/protected_state.py', 'model/src/trace_vl/core_vlm/protected_state_torchops.py',
        'model/tests/test_protected_state.py'}
    need(binding.get('source_commit') == receipt.get('source_commit') == pin['source_commit']
         and set(binding.get('files', {})) == expected and receipt.get('complete') is True and receipt.get('passed') is True
         and receipt.get('exit_code') == 0 and receipt.get('CPU_only') is True and receipt.get('new_operator_only') is True
         and receipt.get('log_sha256') == pin['log_sha256'], 'actual_complete_operator_CPU7_proof_required')
    if not all(sha(Path(package) / name) == expected_sha for name, expected_sha in binding['files'].items()):
        return None  # Changed operator bytes need the newly authored tests; never reuse an unrelated pass.
    log = Path(pin['log']).read_text()
    need(re.findall(r'\bRan (\d+) tests? in\b', log) == [str(protocol['CPU_contracts']['expected_tests'])]
         and re.search(r'(?m)^OK\s*$', log), 'actual_seven_CPU_contracts_log_required')
    return {'passed': True, 'tests': 7, 'bundle_sha256': bundle_sha, 'reused_prior_exact_source': True,
        'log_sha256': pin['log_sha256'], 'log_path': pin['log'], 'source_binding_sha256': pin['source_binding_sha256'],
        'prior_receipt_sha256': sha(pin['receipt']), 'tested_source_files': binding['files']}


def train_command(protocol, protocol_path, out, arm, *, engineering=False):
    command = [protocol['python'], '-B', '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', '--nproc-per-node=4',
        '--module', 'trace_vl.core_vlm.protected_state_train', '--protocol', str(protocol_path), '--arm', arm,
        '--out', str(Path(out) / 'train' / arm), '--memory-cap-gib', '13']
    if engineering:
        command += ['--stop-after', '2']
    return command


def worker(args):
    package = Path(__file__).resolve().parents[1]; protocol_path = package / 'orchestration/protocol.json'
    protocol = read(protocol_path); bundle_sha = verify_package(package); release = verify_assets(protocol)
    need(args.stage.resolve() == Path(protocol['stage']) and args.out.resolve() == Path(protocol['training_root']), 'fixed_stage_and_output_roots_required')
    stage_binding = read(args.stage / 'stage-binding.json')
    need(stage_binding['git_commit'] == args.commit and stage_binding['bundle_sha256'] == bundle_sha
         and stage_binding['backend_contract_sha256'] == protocol['backend_contract_sha256'], 'exact_source_backend_stage_binding_required')
    out = args.out; out.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = (out / '.controller.lock').open('a'); fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    logs = out / 'private/logs'; logs.mkdir(parents=True, exist_ok=True)
    def status(phase, **extra):
        value = {'phase': phase, 'unix': time.time(), 'pid': os.getpid(), 'bundle_sha256': bundle_sha,
            'protocol_sha256': sha(protocol_path), 'shared_GPUs': True, 'per_rank_cap_GiB': 13,
            'partial_quality_read': False, 'unrelated_processes_stopped': 0, **extra}
        write(out / 'status.json', value); print(json.dumps(value), flush=True)
    def run(name, commands, timeout, devices):
        children = []; began = heartbeat = time.monotonic()
        try:
            for index, command in enumerate(commands):
                log = (logs / (name + '-' + str(index) + '.private.log')).open('ab', buffering=0)
                child = subprocess.Popen(command, cwd=package, env=clean_env(protocol, devices[index]), stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                children.append((child, log))
            status(name, child_pids=[child.pid for child, _log in children])
            while True:
                codes = [child.poll() for child, _log in children]
                need(all(code in (None, 0) for code in codes), 'owned_phase_failed_see_private_log')
                if all(code == 0 for code in codes):
                    return
                need(time.monotonic() - began < timeout, 'bounded_owned_phase_timeout')
                if time.monotonic() - heartbeat >= 30:
                    status(name, child_pids=[child.pid for child, _log in children], child_exit_codes=codes,
                           elapsed_seconds=time.monotonic() - began,
                           completed_questions={arm: len(list((out / 'official' / arm / 'questions').glob('*.json'))) for arm in ARMS})
                    heartbeat = time.monotonic()
                time.sleep(1)
        finally:
            for child, log in children:
                if child.poll() is None:
                    try:
                        need(os.getpgid(child.pid) == child.pid, 'owned_private_process_group_required')
                        os.killpg(child.pid, signal.SIGTERM)
                        try:
                            child.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid, signal.SIGKILL); child.wait(timeout=20)
                    except ProcessLookupError:
                        pass
                log.close()
    def stop(_sig, _frame):
        raise KeyboardInterrupt('owned_controller_stop_requested')
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    try:
        cpu = out / 'CPU-contracts.json'
        if not cpu.exists():
            reused = reuse_CPU_proof(protocol, package, bundle_sha)
            if reused is not None:
                write(cpu, reused, immutable=True)
                status('reused-exact-source-CPU7', prior_source_binding_sha256=reused['source_binding_sha256'])
        if not cpu.exists():
            tests = protocol['CPU_contracts']
            run('CPU-torchops-contracts', [[protocol['python'], '-B', '-m', 'unittest', 'discover', '-q', '-s',
                str(package / tests['directory']), '-p', tests['pattern']]], protocol['timeouts']['CPU_seconds'], [''])
            text = (logs / 'CPU-torchops-contracts-0.private.log').read_text()
            need(re.findall(r'\bRan (\d+) tests? in\b', text) == [str(tests['expected_tests'])]
                 and re.search(r'(?m)^OK\s*$', text), 'all_authored_torchops_contracts_required')
            write(cpu, {'passed': True, 'tests': tests['expected_tests'], 'bundle_sha256': bundle_sha,
                'log_sha256': sha(logs / 'CPU-torchops-contracts-0.private.log'),
                'log_path': str(logs / 'CPU-torchops-contracts-0.private.log'), 'reused_prior_exact_source': False}, immutable=True)
        cpu_value = read(cpu)
        need(cpu_value.get('passed') is True and cpu_value.get('tests') == 7 and cpu_value.get('bundle_sha256') == bundle_sha
             and cpu_value.get('log_sha256') == sha(cpu_value['log_path']), 'existing_CPU_contract_receipt_changed')
        if cpu_value.get('reused_prior_exact_source') is True:
            need(cpu_value == reuse_CPU_proof(protocol, package, bundle_sha), 'reused_exact_source_CPU_proof_changed')
        engineering = out / 'engineering'; probe = engineering / 'single-GPU-probe/receipt.json'
        if not probe.exists():
            status('shared-capacity-preflight', **shared_capacity(protocol, first_only=True))
            run('single-GPU-two-real-updates-both-arms', [[protocol['python'], '-B', '-m', 'trace_vl.core_vlm.protected_state_probe',
                '--protocol', str(protocol_path), '--out', str(probe.parent), '--memory-cap-gib', '13']],
                protocol['timeouts']['single_GPU_probe_seconds'], ['0'])
        validate_probe(read(probe), release['id'])
        for arm in ARMS:
            if checkpoint(engineering, arm, 2) is None:
                status('shared-capacity-preflight', **shared_capacity(protocol))
                run('DDP-CP2-' + arm, [train_command(protocol, protocol_path, engineering, arm, engineering=True)],
                    protocol['timeouts']['DDP_CP2_arm_seconds'], ['0,1,2,3'])
        write(engineering / 'paired-CP2-audit.json', paired_audit(protocol, engineering, 2, release['id']), immutable=True)
        for arm in ARMS:
            if checkpoint(out, arm, 256) is None:
                status('shared-capacity-preflight', **shared_capacity(protocol))
                run('formal-CP256-' + arm, [train_command(protocol, protocol_path, out, arm)],
                    protocol['timeouts']['formal_arm_seconds'], ['0,1,2,3'])
        write(out / 'paired-training-audit.json', paired_audit(protocol, out, 256, release['id']), immutable=True)
        # New checkpoint-aware adapter; never substitute the frozen old LoRA-only loader.
        evaluate = package / protocol['evaluation']['entry']; scorer = package / protocol['evaluation']['scorer']
        need(evaluate.is_file() and scorer.is_file(), 'new_operator_aware_public_adapter_required')
        for arm in ARMS:
            cp = out / 'train' / arm / 'checkpoint-000256'; smoke = engineering / 'official-TRAIN-smoke' / arm / 'smoke-ok.json'
            if not smoke.exists():
                status('shared-capacity-preflight', **shared_capacity(protocol, first_only=True))
                run('official-TRAIN-smoke-' + arm, [[protocol['python'], '-B', str(evaluate), '--protocol', str(protocol_path),
                    '--checkpoint', str(cp), '--arm', arm, '--out', str(smoke.parent), '--smoke', '--shards', '1', '--shard', '0',
                    '--device', 'cuda:0']], protocol['timeouts']['official_smoke_arm_seconds'], ['0'])
            value = read(smoke)
            need(value.get('complete') is True and value.get('passed') is True and value.get('engineering_only') is True
                 and value.get('benchmark_questions_read') == 0 and value.get('arm') == arm
                 and value.get('checkpoint_complete_sha256') == sha(cp / 'complete.json')
                 and value.get('fresh_cache_events') == 13 and value.get('A_B_A_isolation_exact') is True
                 and len(value.get('cases', [])) == 4 and all(case.get('passed') is True for case in value['cases']),
                 'new_operator_TRAIN_public_prompt_smoke_required')
        for arm in ARMS:
            base = [protocol['python'], '-B', str(evaluate), '--protocol', str(protocol_path), '--checkpoint',
                str(out / 'train' / arm / 'checkpoint-000256'), '--arm', arm, '--out', str(out / 'official' / arm), '--shards', '4']
            run('publish-official-run-' + arm, [base + ['--publish-only', '--shard', '0']], 300, [''])
            status('shared-capacity-preflight', **shared_capacity(protocol))
            run('official3035-' + arm, [base + ['--shard', str(index), '--device', 'cuda:0'] for index in range(4)],
                protocol['timeouts']['official_arm_seconds'], [str(index) for index in range(4)])
        run('complete-paired-official-score', [[protocol['python'], '-B', str(scorer), '--protocol', str(protocol_path),
            '--root', str(out), '--out', str(out / 'official-report.json')]], protocol['timeouts']['score_seconds'], [''])
        report = read(out / 'official-report.json')
        need(report.get('complete') is True and report.get('decisions_per_arm') == 3035, 'both_complete3035_official_report_required')
        write(out / 'export/completion.json', {'complete': True, 'passed': True, 'bundle_sha256': bundle_sha,
            'model_release_id': release['id'], 'protocol_sha256': sha(protocol_path), 'paired_training_audit_sha256': sha(out / 'paired-training-audit.json'),
            'official_report_sha256': sha(out / 'official-report.json'), 'new_training_updates_per_arm': 256,
            'unrelated_processes_stopped': 0, 'shared_GPU_cap_GiB_per_rank': 13}, immutable=True)
        status('complete', passed=True)
    except BaseException as error:
        (out / 'private/controller-error.txt').write_text(traceback.format_exc())
        status('held', passed=False, error_type=type(error).__name__, hold_code=str(error) if isinstance(error, ValueError) else 'inspect_private_logs')
        raise


def stage(args):
    need(re.fullmatch(r'[a-f0-9]{40}', args.commit), 'exact_commit_required')
    def git(name):
        return subprocess.check_output(['git', '-C', str(REPO), 'show', args.commit + ':' + str(REPO_PACKAGE / name)], timeout=60)
    raw = git('bundle-manifest.json'); manifest = json.loads(raw)
    need(manifest.get('source_only') is True and manifest.get('files'), 'new_source_only_bundle_required')
    members = {'bundle-manifest.json': raw}
    for name, expected in manifest['files'].items():
        relative = Path(name)
        need(not relative.is_absolute() and '..' not in relative.parts, 'safe_source_member_required')
        data = git(name); need(hashlib.sha256(data).hexdigest() == expected, 'committed_source_hash_changed'); members[name] = data
    need(Path(__file__).read_bytes() == members['orchestration/controller.py'], 'exact_committed_bootstrap_file_required')
    args.stage = args.stage.resolve(); args.out = args.out.resolve()
    need(args.stage == STAGE and args.out == OUT, 'dedicated_new_training_roots_required')
    args.stage.mkdir(parents=True, exist_ok=True)
    with (args.stage / '.stage.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, data in members.items():
            path = args.stage / name; path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                need(path.read_bytes() == data, 'existing_staged_source_differs')
            else:
                with path.open('xb') as handle:
                    handle.write(data)
        protocol = read(args.stage / 'orchestration/protocol.json')
        need(sha(protocol['backend_contract']) == protocol['backend_contract_sha256'], 'inspected_backend_contract_required')
        binding = {'git_commit': args.commit, 'bundle_sha256': hashlib.sha256(raw).hexdigest(),
            'protocol_sha256': sha(args.stage / 'orchestration/protocol.json'), 'backend_contract_sha256': protocol['backend_contract_sha256'],
            'stage': str(args.stage), 'out': str(args.out)}
        write(args.stage / 'stage-binding.json', binding, immutable=True)
        launch = args.stage / 'launch'; launch.mkdir(exist_ok=True)
        if (launch / 'launched.json').exists():
            print('EXISTING_PROTECTED_STATE_LAUNCH=' + (launch / 'launched.json').read_text(), flush=True); return
        need(not (launch / 'starting.json').exists(), 'prior_partial_owned_launch_requires_review')
        write(launch / 'starting.json', binding, immutable=True)
        with (launch / 'controller.private.log').open('ab', buffering=0) as log:
            child = subprocess.Popen([PYTHON, '-B', str(args.stage / 'orchestration/controller.py'), '--_worker', '--commit', args.commit,
                '--stage', str(args.stage), '--out', str(args.out)], cwd=args.stage, env=clean_env(protocol), stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        value = {**binding, 'pid': child.pid, 'started_unix': time.time(), 'status': 'detached-not-yet-admitted'}
        write(launch / 'launched.json', value, immutable=True); print('PROTECTED_STATE_LAUNCH=' + json.dumps(value), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--commit', required=True)
    parser.add_argument('--stage', type=Path, default=STAGE); parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--_worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(); os.umask(0o077)
    worker(args) if args._worker else stage(args)
