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
REPO_PACKAGE = Path('research_proposals/protected_state_scale20k_20261207')
STAGE = Path('/data/yyy/tracevl-protected-state-scale20k-20261207-001')
OUT = Path('/data/yyy/tracevl-runs/protected-state-scale20k-20261207-001')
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
    need(protocol.get('protocol') == 'protected-state-scale20k-paired-joint-QA-v1' and protocol.get('arms') == list(ARMS), 'fixed_new_protocol_required')
    training = protocol['training']
    for path, pin in (('manifest', 'manifest_sha256'), ('media_index', 'media_index_sha256'),
                      ('dev_manifest', 'dev_manifest_sha256'), ('dev_media_index', 'dev_media_index_sha256')):
        need(sha(training[path]) == training[pin], 'qualified_unique_scale_TRAIN_asset_changed')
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
    need(training['updates'] == 1024 and training['qualified_TRAIN_examples'] == 16384 and training['global_batch'] == 16 and training['accumulation'] == 4
         and training['microbatch_size'] == 1 and training['memory_cap_gib'] == 13
         and training['fresh_optimizer'] is True and training['gradient_checkpointing'] is True,
         'frozen_shared_GPU_recipe_required')
    return release



def bind_runtime_protocol(source, source_path):
    """Freeze actual prepared data identities, never fabricate authored hashes."""
    prepared = source['data_preparation']
    receipt_path = Path(source['training']['data_complete'])
    receipt = read(receipt_path)
    target = source['training']['qualified_TRAIN_examples']
    need(receipt.get('identity') == {'config_sha256': sha(Path(source['stage']) / prepared['config']),
         'producer_sha256': sha(Path(source['stage']) / prepared['entry']), 'policy': source['training']['observation_policy']},
         'prepared_data_config_or_producer_identity_differs')
    need(receipt.get('updates_per_arm') == source['training']['updates']
         and receipt.get('repeated_question_padding') == 0 and receipt.get('exact_byte_split_disjoint') is True
         and receipt.get('dev_excludes_declared_prior_training_sources') is True,
         'prepared_unique_source_disjoint_train_dev_scale_required')
    need(receipt.get('complete') is True and receipt.get('source_split_disjoint') is True
         and receipt.get('protocol_policy') == source['training']['observation_policy']
         and receipt.get('selected_target') == target and receipt.get('train_examples') == target
         and receipt.get('train_unique_ids') == target, 'complete_unique_expanded_TRAIN_and_split_proof_required')
    need(Path(source['training']['manifest']).parent == Path(prepared['output'])
         and Path(source['training']['media_index']).parent == Path(prepared['output']),
         'fixed_private_prepared_data_paths_required')
    value = json.loads(json.dumps(source))
    training = value['training']
    training.update(manifest_sha256=receipt['train_manifest_sha256'],
        media_index_sha256=receipt['train_media_index_sha256'], data_complete_sha256=sha(receipt_path),
        dev_manifest_sha256=receipt['dev_manifest_sha256'], dev_media_index_sha256=receipt['dev_media_index_sha256'],
        general_QA=receipt['mixture_counts']['general'], temporal_QA=receipt['mixture_counts']['temporal'])
    need(training['general_QA'] == source['training']['general_QA'] == 8192
         and training['temporal_QA'] == source['training']['temporal_QA'] == 8192
         and training['general_QA'] + training['temporal_QA'] == target, 'expanded_balanced_mixture_count_mismatch')
    for path, pin in (('manifest', 'manifest_sha256'), ('media_index', 'media_index_sha256'),
                      ('dev_manifest', 'dev_manifest_sha256'), ('dev_media_index', 'dev_media_index_sha256')):
        need(sha(training[path]) == training[pin], 'prepared_TRAIN_file_hash_differs')
    value['data_receipt_sha256'] = sha(receipt_path)
    value['data_binding'] = {'source_protocol_sha256': sha(source_path),
        'data_receipt_sha256': sha(receipt_path), 'preparation_config_sha256': sha(Path(source['stage']) / prepared['config']),
        'dev_manifest_sha256': receipt['dev_manifest_sha256'], 'dev_media_index_sha256': receipt['dev_media_index_sha256'],
        'source_split_disjoint': True, 'frozen_before_training': True}
    return value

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
    need(run.get('protocol') == 'protected-state-scale20k-paired-joint-QA-v1' and run.get('protected_state_arm') == arm
         and receipt.get('run') == run.get('id') and receipt.get('update') == update and receipt.get('files'), 'new_checkpoint_run_or_update_misbinding')
    for name, expected in receipt['files'].items():
        relative = Path(name)
        need(not relative.is_absolute() and '..' not in relative.parts and sha(marker.parent / relative) == expected, 'owned_checkpoint_file_changed')
    return {'run': run, 'receipt': receipt, 'complete_sha256': sha(marker)}


def paired_audit(protocol, root, target, release_id):
    items = {arm: checkpoint(root, arm, target) for arm in ARMS}
    need(all(items.values()), 'both_complete_paired_checkpoints_required')
    schedules = {item['run']['protected_state_schedule_sha256'] for item in items.values()}
    need(len(schedules) == 1, 'same_expanded_unique_TRAIN_schedule_required')
    result = {'complete': True, 'passed': True, 'target_update': target, 'release_id': release_id,
              'same_complete_schedule': True, 'new_optimizers': True, 'quality_read': False,
              'data_receipt_sha256': protocol['training']['data_complete_sha256'], 'arms': {}}
    actual_orders = {}
    for arm, item in items.items():
        run = item['run']; initial = read(Path(root) / 'train' / arm / 'initialization.json')
        need(run.get('manifest_sha256') == protocol['training']['manifest_sha256']
             and run.get('config', {}).get('data_complete_sha256') == protocol['training']['data_complete_sha256']
             and run.get('config', {}).get('updates') == protocol['training']['updates'],
             'new_unique_data_and_frozen_target_checkpoint_binding_required')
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
        need(all(all(type(entry.get(key)) in (int, float) and math.isfinite(entry[key]) and entry[key] > 0
                     for key in ('lora_gradient_norm_after_clip', 'protected_state_gradient_norm_after_clip',
                                 'lora_parameter_update_l2', 'protected_state_parameter_update_l2'))
                 and math.isfinite(entry.get('loss', float('nan'))) for entry in metrics),
             'real_finite_QA_LoRA_and_operator_gradients_and_updates_required')
        actual_orders[arm] = [entry['question_ids_by_rank'] for entry in metrics]
        if target == protocol['training']['updates']:
            actual_ids = [value for entry in metrics for ids in entry['question_ids_by_rank'] for value in ids]
            need(len(actual_ids) == len(set(actual_ids)) == protocol['training']['qualified_TRAIN_examples']
                 and set(actual_ids) == set(run['ids']), 'formal_TRAIN_must_cover_exact_unique_qualified_population_once')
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


def prior_source_files(protocol, package, names):
    pin = protocol['prior_engineering']
    root = Path(pin['stage'])
    need(sha(root / 'bundle-manifest.json') == pin['bundle_manifest_sha256'], 'prior_engineering_source_manifest_changed')
    old = read(root / 'bundle-manifest.json')['files']
    for name in names:
        need(name in old and sha(root / name) == old[name], 'prior_engineering_source_bytes_changed')
    return {name: old[name] for name in names} if all(sha(Path(package) / name) == old[name] for name in names) else None


def reuse_CPU_proof(protocol, package, bundle_sha):
    pin = protocol['CPU_contracts']['reuse']
    names = ('model/src/trace_vl/__init__.py', 'model/src/trace_vl/core_vlm/__init__.py',
        'model/src/trace_vl/core_vlm/protected_state.py', 'model/src/trace_vl/core_vlm/protected_state_torchops.py',
        'model/tests/test_protected_state.py')
    if not Path(pin['receipt']).exists():
        return None
    files = prior_source_files(protocol, package, names)
    if files is None:
        return None
    need(sha(pin['receipt']) == pin['receipt_sha256'], 'prior_CPU_receipt_changed')
    receipt = read(pin['receipt'])
    need(receipt.get('passed') is True and receipt.get('tests') == 7
         and receipt.get('bundle_sha256') == protocol['prior_engineering']['bundle_manifest_sha256']
         and receipt.get('log_sha256') == pin['log_sha256'] and sha(pin['log']) == pin['log_sha256'],
         'actual_complete_exact_source_operator_CPU7_proof_required')
    log = Path(pin['log']).read_text()
    need(re.findall(r'\bRan (\d+) tests? in\b', log) == [str(protocol['CPU_contracts']['expected_tests'])]
         and re.search(r'(?m)^OK\s*$', log), 'actual_seven_CPU_contracts_log_required')
    return {'passed': True, 'tests': 7, 'bundle_sha256': bundle_sha, 'reused_prior_exact_source': True,
        'log_sha256': pin['log_sha256'], 'log_path': pin['log'],
        'prior_bundle_manifest_sha256': protocol['prior_engineering']['bundle_manifest_sha256'],
        'prior_receipt_sha256': sha(pin['receipt']), 'tested_source_files': files}


def reuse_native_proof(protocol, package):
    """Reuse unchanged math/roundtrip proof; changed data still needs fresh DDP CP2."""
    pin = protocol['prior_engineering']
    names = ('model/src/trace_vl/core_vlm/protected_state.py',
        'model/src/trace_vl/core_vlm/protected_state_torchops.py',
        'model/src/trace_vl/core_vlm/protected_state_native.py',
        'model/src/trace_vl/core_vlm/protected_state_validation.py',
        'model/src/trace_vl/core_vlm/native.py', 'model/src/trace_vl/core_vlm/train.py',
        'model/src/trace_vl/v3/backbone.py', 'model/src/trace_vl/v3/config.py')
    files = prior_source_files(protocol, package, names)
    need(files is not None, 'changed_native_math_requires_new_operator_admission')
    need(sha(pin['native_probe_receipt']) == pin['native_probe_receipt_sha256'], 'prior_native_probe_receipt_changed')
    release = read(Path(pin['stage']) / 'model/protected-state-release.json')
    need(sha(Path(pin['stage']) / 'model/protected-state-release.json')
         == read(Path(pin['stage']) / 'bundle-manifest.json')['files']['model/protected-state-release.json'],
         'prior_native_probe_release_changed')
    validate_probe(read(pin['native_probe_receipt']), release['id'])
    return {'complete': True, 'passed': True, 'reused_unchanged_native_math': True,
        'proof_scope': 'native operator parity and checkpoint roundtrip only; not new data or efficacy',
        'prior_receipt_sha256': pin['native_probe_receipt_sha256'],
        'prior_bundle_manifest_sha256': pin['bundle_manifest_sha256'], 'tested_source_files': files,
        'new_data_four_rank_two_update_admission_required': True}



def wait_external_data_preparation(protocol, package, out, status):
    """Reuse only the separately launched exact owned preparer; never duplicate it."""
    prepared = protocol['data_preparation']
    marker = Path(protocol['training']['data_complete'])
    launch_path = Path(prepared['external_launch_receipt'])
    if not launch_path.exists():
        return False
    launch, launch_sha = read(launch_path), sha(launch_path)
    command = [protocol['python'], '-B', str(Path(package) / prepared['entry']),
        '--config', str(Path(package) / prepared['config']), '--out', prepared['output']]
    need(launch.get('owned') is True and type(launch.get('pid')) is int and launch['pid'] > 1
         and launch.get('command') == command and launch.get('out') == prepared['output']
         and launch.get('config_sha256') == sha(Path(package) / prepared['config'])
         and launch.get('producer_sha256') == sha(Path(package) / prepared['entry'])
         and re.fullmatch(r'[a-f0-9]{40}', launch.get('commit', '')),
         'external_owned_preparer_command_or_frozen_source_differs')
    pid = launch['pid']; began = heartbeat = time.monotonic(); start_ticks = None
    while not marker.exists():
        need(sha(launch_path) == launch_sha, 'external_preparer_launch_receipt_changed')
        try:
            proc = Path('/proc') / str(pid)
            actual = [part.decode() for part in (proc / 'cmdline').read_bytes().split(b'\0') if part]
            stat = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
            ticks = stat[19]
            need(proc.stat().st_uid == os.getuid() and actual == command and stat[0] != 'Z',
                 'external_preparer_PID_not_the_exact_owned_live_command')
            if start_ticks is None:
                start_ticks = ticks
            need(ticks == start_ticks, 'external_preparer_PID_was_reused')
        except FileNotFoundError:
            need(marker.exists(), 'external_owned_preparer_exited_without_complete_data')
        need(time.monotonic() - began < protocol['timeouts']['data_preparation_seconds'],
             'bounded_external_data_preparation_timeout')
        if time.monotonic() - heartbeat >= 30:
            status('waiting-owned-external-data-preparation', external_owned_pid=pid,
                   elapsed_seconds=time.monotonic() - began, launch_receipt_sha256=launch_sha,
                   duplicate_preparation_started=False)
            heartbeat = time.monotonic()
        if not marker.exists():
            time.sleep(2)
    need(sha(launch_path) == launch_sha, 'completed_external_preparer_launch_receipt_changed')
    write(Path(out) / 'engineering/data-preparation-handoff.json',
        {'complete': True, 'reused_external_owned_preparation': True, 'launch_receipt_sha256': launch_sha,
         'producer_sha256': launch['producer_sha256'], 'config_sha256': launch['config_sha256'],
         'external_owned_pid': pid, 'duplicate_preparation_started': False,
         'complete_sha256': sha(marker), 'external_process_stopped': False}, immutable=True)
    return True


def formal_disk_capacity(protocol):
    stat = os.statvfs(protocol['training_root'])
    free_gib = stat.f_bavail * stat.f_frsize / 2**30
    minimum = protocol['resources']['minimum_start_disk_GiB']
    need(minimum == 80 and free_gib >= minimum, 'formal_start_requires80GiB_available_disk')
    need(protocol['training']['feature_cache_max_gib'] == 96
         and protocol['training']['feature_cache_reserve_gib'] == 40, 'bounded_new_cache96GiB_reserve40GiB_required')
    return {'free_disk_GiB': free_gib, 'minimum_formal_start_disk_GiB': minimum,
            'new_feature_cache_max_GiB': 96, 'filesystem_reserve_GiB': 40,
            'legacy_cache_evicted': False}


def train_command(protocol, protocol_path, out, arm, *, engineering=False):
    command = [protocol['python'], '-B', '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', '--nproc-per-node=4',
        '--module', 'trace_vl.core_vlm.protected_state_train', '--protocol', str(protocol_path), '--arm', arm,
        '--out', str(Path(out) / 'train' / arm), '--memory-cap-gib', '13']
    if engineering:
        command += ['--stop-after', '2']
    return command


def worker(args):
    package = Path(__file__).resolve().parents[1]; protocol_path = package / 'orchestration/protocol.json'
    protocol = read(protocol_path); source_protocol_path = protocol_path
    bundle_sha = verify_package(package)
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
                status('reused-exact-source-CPU7', prior_bundle_manifest_sha256=reused['prior_bundle_manifest_sha256'])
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
        scaled_cpu = out / 'CPU-scale-contracts.json'
        if not scaled_cpu.exists():
            tests = protocol['CPU_scale_contracts']
            run('CPU-scaled-loader-contracts', [[protocol['python'], '-B', '-m', 'unittest', 'discover', '-q', '-s',
                str(package / tests['directory']), '-p', tests['pattern']]], protocol['timeouts']['CPU_seconds'], [''])
            log = logs / 'CPU-scaled-loader-contracts-0.private.log'
            text = log.read_text()
            need(re.findall(r'\bRan (\d+) tests? in\b', text) == [str(tests['expected_tests'])]
                 and re.search(r'(?m)^OK\s*$', text), 'new_scaled_loader_CPU_contracts_required')
            write(scaled_cpu, {'passed': True, 'tests': tests['expected_tests'], 'bundle_sha256': bundle_sha,
                'log_sha256': sha(log), 'log_path': str(log), 'reused_prior_exact_source': False}, immutable=True)
        scaled_value = read(scaled_cpu)
        need(scaled_value.get('passed') is True and scaled_value.get('tests') == protocol['CPU_scale_contracts']['expected_tests']
             and scaled_value.get('bundle_sha256') == bundle_sha and sha(scaled_value['log_path']) == scaled_value['log_sha256'],
             'new_scaled_loader_CPU_receipt_changed')
        prepared = protocol['data_preparation']
        reused_external = wait_external_data_preparation(protocol, package, out, status)
        if not Path(protocol['training']['data_complete']).exists():
            need(reused_external is False, 'external_preparation_handoff_cannot_be_duplicated')
            run('prepare-expanded-unique-QA-data', [[protocol['python'], '-B', str(package / prepared['entry']),
                '--config', str(package / prepared['config']), '--out', prepared['output']]],
                protocol['timeouts']['data_preparation_seconds'], [''])
        frozen = bind_runtime_protocol(protocol, source_protocol_path)
        protocol_path = out / 'private/protocol.frozen.json'
        write(protocol_path, frozen, immutable=True)
        protocol = read(protocol_path); release = verify_assets(protocol)
        status('expanded-data-frozen', data_receipt_sha256=protocol['training']['data_complete_sha256'],
               unique_TRAIN_examples=protocol['training']['qualified_TRAIN_examples'], target_updates=protocol['training']['updates'])
        engineering = out / 'engineering'
        write(engineering / 'reused-native-proof.json', reuse_native_proof(protocol, package), immutable=True)
        for arm in ARMS:
            if checkpoint(engineering, arm, 2) is None:
                status('shared-capacity-preflight', **shared_capacity(protocol))
                run('DDP-CP2-' + arm, [train_command(protocol, protocol_path, engineering, arm, engineering=True)],
                    protocol['timeouts']['DDP_CP2_arm_seconds'], ['0,1,2,3'])
        write(engineering / 'paired-CP2-audit.json', paired_audit(protocol, engineering, 2, release['id']), immutable=True)
        target = protocol['training']['updates']
        for arm in ARMS:
            if checkpoint(out, arm, target) is None:
                status('formal-shared-capacity-preflight', **shared_capacity(protocol), **formal_disk_capacity(protocol))
                run('formal-CP' + str(target) + '-' + arm, [train_command(protocol, protocol_path, out, arm)],
                    protocol['timeouts']['formal_arm_seconds'], ['0,1,2,3'])
        write(out / 'paired-training-audit.json', paired_audit(protocol, out, target, release['id']), immutable=True)
        # New checkpoint-aware adapter; never substitute the frozen old LoRA-only loader.
        evaluate = package / protocol['evaluation']['entry']; scorer = package / protocol['evaluation']['scorer']
        need(evaluate.is_file() and scorer.is_file(), 'new_operator_aware_public_adapter_required')
        for arm in ARMS:
            cp = out / 'train' / arm / f'checkpoint-{target:06d}'; smoke = engineering / 'official-TRAIN-smoke' / arm / 'smoke-ok.json'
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
                str(out / 'train' / arm / f'checkpoint-{target:06d}'), '--arm', arm, '--out', str(out / 'official' / arm), '--shards', '4']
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
            'official_report_sha256': sha(out / 'official-report.json'), 'new_training_updates_per_arm': target, 'qualified_unique_TRAIN_examples': protocol['training']['qualified_TRAIN_examples'],
            'data_receipt_sha256': protocol['training']['data_complete_sha256'],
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
