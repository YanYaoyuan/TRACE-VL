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
import shutil
import subprocess
import time
import traceback

REPO = Path('/data/yyy/TRACE-VL')
REPO_PACKAGE = Path('research_proposals/protected_state_r32_20261207')
STAGE = Path('/data/yyy/tracevl-protected-state-r32-20261207-004')
OUT = Path('/data/yyy/tracevl-runs/protected-state-r32-20261207-004')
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
    need(protocol.get('protocol') == 'protected-state-r32-paired-joint-QA-v1' and protocol.get('arms') == list(ARMS), 'fixed_new_protocol_required')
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
    need(training['updates'] == 1024 and training['qualified_TRAIN_examples'] == 16384 and training['global_batch'] == 16 and training['microbatch_size'] in (2, 4)
         and training['accumulation'] * training['microbatch_size'] == 4 and training['memory_cap_gib'] == 39
         and training['lora_rank'] == 32 and training['lora_alpha'] == 64
         and training.get('legacy_feature_cache_reuse') is False
         and training['fresh_optimizer'] is True and training['gradient_checkpointing'] is True,
         'frozen_shared_GPU_recipe_required')
    return release



def bind_runtime_protocol(source, source_path, microbatch, *, engineering=False, admission=None):
    """Reuse the exact completed16K receipt and freeze an admitted batch recipe."""
    need(microbatch in (2, 4), 'real_microbatch2_or4_required')
    receipt_path = Path(source['training']['data_complete'])
    need(sha(receipt_path) == source['training']['data_complete_sha256'], 'frozen_existing16K_receipt_changed')
    receipt = read(receipt_path)
    need(receipt.get('complete') is True and receipt.get('passed') is True
         and receipt.get('train_examples') == receipt.get('train_unique_ids') == 16384
         and receipt.get('dev_examples') == 512 and receipt.get('updates_per_arm') == 1024
         and receipt.get('source_split_disjoint') is True and receipt.get('exact_byte_split_disjoint') is True
         and receipt.get('dev_excludes_declared_prior_training_sources') is True
         and receipt.get('repeated_question_padding') == 0
         and receipt.get('mixture_counts') == {'general': 8192, 'temporal': 8192}, 'existing_qualified16K_receipt_required')
    value = json.loads(json.dumps(source)); training = value['training']
    training.update(microbatch_size=microbatch, accumulation=4 // microbatch)
    for path, receipt_key in (('manifest', 'train_manifest_sha256'), ('media_index', 'train_media_index_sha256'),
                              ('dev_manifest', 'dev_manifest_sha256'), ('dev_media_index', 'dev_media_index_sha256')):
        need(training[path + '_sha256'] == receipt[receipt_key] == sha(training[path]), 'reused16K_asset_changed')
    value['data_receipt_sha256'] = sha(receipt_path)
    value['data_binding'] = {'source_protocol_sha256': sha(source_path), 'data_receipt_sha256': sha(receipt_path),
        'source_split_disjoint': True, 'frozen_before_training': True, 'reused_preparation': True}
    value['engineering_only'] = engineering
    if admission is not None:
        need(not engineering and admission.get('passed') is True and admission.get('selected_microbatch') == microbatch,
             'paired_batch_admission_required')
        value['admission'] = admission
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
            'per_rank_torch_cap_GiB': 39, 'unrelated_processes_stopped': 0}


def checkpoint(root, arm, update):
    folder = Path(root) / 'train' / arm; marker = folder / f'checkpoint-{update:06d}/complete.json'
    if not marker.exists():
        return None
    run, receipt = read(folder / 'run.json'), read(marker)
    need(run.get('protocol') == 'protected-state-r32-paired-joint-QA-v1' and run.get('protected_state_arm') == arm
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
        need(run['protected_state_release']['id'] == release_id and initial.get('parent_subblocks_exact') is True
             and initial.get('parent_lora_migration', {}).get('passed') is True
             and initial.get('gates_zero') is True and initial.get('fresh_optimizer') is True,
             'matched_parent_exact_zero_gates_and_new_optimizer_required')
        folder = Path(root) / 'train' / arm
        metrics = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines() if line]
        need([entry['update'] for entry in metrics] == list(range(1, target + 1))
             and all(entry['effective_batch_size'] == 16 and entry['microbatch_size'] == protocol['training']['microbatch_size']
                 and len(entry['question_ids_by_rank']) == 4 and all(len(ids) == 4 for ids in entry['question_ids_by_rank'])
                 and entry['peak_allocated_gib_max'] <= 39 and entry['peak_reserved_gib_max'] <= 39 for entry in metrics),
             'actual_batched_four_rank_updates_and39GiB_cap_required')
        need(all(all(type(entry.get(key)) in (int, float) and math.isfinite(entry[key]) and entry[key] > 0
                     for key in ('lora_gradient_norm_after_clip', 'protected_state_gradient_norm_after_clip',
                                 'lora_parameter_update_l2', 'protected_state_parameter_update_l2',
                                 'new_rank_gradient_norm_after_clip', 'mlp_gradient_norm_after_clip',
                                 'new_rank_parameter_update_l2', 'mlp_parameter_update_l2'))
                 and math.isfinite(entry.get('loss', float('nan'))) for entry in metrics),
             'real_finite_QA_LoRA_and_operator_gradients_and_updates_required')
        actual_orders[arm] = [entry['question_ids_by_rank'] for entry in metrics]
        if target == protocol['training']['updates']:
            actual_ids = [value for entry in metrics for ids in entry['question_ids_by_rank'] for value in ids]
            need(len(actual_ids) == len(set(actual_ids)) == protocol['training']['qualified_TRAIN_examples']
                 and set(actual_ids) == set(run['ids']), 'formal_TRAIN_must_cover_exact_unique_qualified_population_once')
        migration = initial.get('parent_lora_migration', {})
        need(all(migration.get(key) is True for key in ('passed', 'parent_subblocks_exact', 'new_A_nonzero',
             'new_B_zero', 'new_MLP_B_zero', 'initial_delta_preserved'))
             and migration.get('old_rank') == 8 and migration.get('new_rank') == 32
             and migration.get('old_alpha') == 16 and migration.get('new_alpha') == 64,
             'function_preserving_common_parent_rank_migration_required')
        for rank in range(4):
            migrated = read(folder / ('migration-parity-rank' + str(rank) + '.json'))
            need(migrated.get('passed') is True and migrated.get('targets_exact') is True
                 and migrated.get('max_abs_logit_gap', float('inf')) <= migrated.get('tolerance', 0)
                 and migrated.get('tolerance', 1) <= .25, 'actual_parent_to_r32_function_parity_required')
            batched = read(folder / ('batch-parity-rank' + str(rank) + '.json'))
            need(batched.get('passed') is True and batched.get('batch_size') == protocol['training']['microbatch_size']
                 and all(batched.get(key) is True for key in ('targets_exact', 'native_prefix_MRoPE_exact',
                     'padding_right_only', 'independent_row_parity', 'permutation_isolation', 'real_native_LM_batch',
                     'same_shape_independent_reference', 'zero_gate_native_batch_exact')),
                 'actual_independent_native_microbatch_parity_required')
            if target == 2:
                trained = read(folder / ('trained-batch-parity-rank' + str(rank) + '.json'))
                need(trained.get('passed') is True and trained.get('batch_size') == protocol['training']['microbatch_size']
                     and all(trained.get(key) is True for key in ('targets_exact', 'native_prefix_MRoPE_exact',
                         'padding_right_only', 'independent_row_parity', 'permutation_isolation', 'real_native_LM_batch',
                         'same_shape_independent_reference')),
                     'nonzero_trained_gate_native_batch_isolation_required')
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


def formal_disk_capacity(protocol):
    stat = os.statvfs(protocol['training_root'])
    free_gib = stat.f_bavail * stat.f_frsize / 2**30
    minimum = protocol['resources']['minimum_start_disk_GiB']
    need(minimum == 40 and free_gib >= minimum, 'formal_start_requires40GiB_available_disk')
    need(protocol['training']['feature_cache_max_gib'] == 64
         and protocol['training']['feature_cache_reserve_gib'] == 40, 'bounded_new_cache64GiB_reserve40GiB_required')
    return {'free_disk_GiB': free_gib, 'minimum_formal_start_disk_GiB': minimum,
            'new_feature_cache_max_GiB': 64, 'filesystem_reserve_GiB': 40,
            'legacy_cache_evicted': False}


def retire_owned_training_cache(protocol, out):
    receipt = Path(out) / 'engineering/retired-training-cache.json'
    audit = Path(out) / 'paired-training-audit.json'
    need(read(audit).get('passed') is True, 'both_final_trainings_must_finish_before_cache_retirement')
    cache = Path(protocol['training']['feature_cache'])
    expected = Path(out).resolve() / 'train-features'
    need(not cache.is_symlink() and cache.resolve() == expected
         and expected == OUT / 'train-features', 'only_exact_new_owned_training_cache_may_be_retired')
    if receipt.exists():
        value = read(receipt)
        need(value.get('complete') is True and value.get('paired_training_audit_sha256') == sha(audit)
             and not cache.exists(), 'training_cache_retirement_receipt_changed')
        return
    locks = []
    try:
        for arm in ARMS:
            lock = (Path(out) / 'train' / arm / '.train.lock').open('a')
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); locks.append(lock)
        files = byte_count = 0
        if cache.exists():
            for base, directories, names in os.walk(cache, followlinks=False):
                for name in directories + names:
                    item = Path(base) / name
                    need(not item.is_symlink() and item.resolve().is_relative_to(expected),
                         'owned_cache_symlink_or_escape_forbidden')
                    if item.is_file():
                        files += 1; byte_count += item.stat().st_size
            shutil.rmtree(cache)
        need(not cache.exists(), 'owned_ephemeral_training_cache_retirement_failed')
        write(receipt, {'complete': True, 'owned_path': str(cache), 'deleted_files': files,
            'deleted_bytes': byte_count, 'paired_training_audit_sha256': sha(audit),
            'both_trainer_locks_exclusive': True, 'old_cache_data_checkpoints_changed': False}, immutable=True)
    finally:
        for lock in locks:
            lock.close()


def official_disk_capacity(protocol, first):
    stat = os.statvfs(protocol['training_root'])
    free = stat.f_bavail * stat.f_frsize / 2**30
    minimum = protocol['resources']['minimum_official_first_arm_disk_GiB' if first else 'minimum_official_second_arm_disk_GiB']
    need(free >= minimum, 'fresh_official_cache_disk_capacity_insufficient')
    return {'free_disk_GiB': free, 'required_disk_GiB': minimum, 'fresh_canonical_features': True}


def train_command(protocol, protocol_path, out, arm, *, engineering=False):
    command = [protocol['python'], '-B', '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', '--nproc-per-node=4',
        '--module', 'trace_vl.core_vlm.protected_state_train', '--protocol', str(protocol_path), '--arm', arm,
        '--out', str(Path(out) / 'train' / arm), '--memory-cap-gib', '39']
    if engineering:
        command += ['--stop-after', '2']
    return command


class OwnedPhaseFailure(ValueError):
    def __init__(self, name, codes, logs):
        super().__init__('owned_phase_failed_' + name)
        self.codes, self.logs = codes, logs
    def is_oom(self):
        return any('out of memory' in Path(path).read_text(errors='replace').lower() for path in self.logs)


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
            'protocol_sha256': sha(protocol_path), 'shared_GPUs': False, 'per_rank_cap_GiB': 39,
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
                if not all(code in (None, 0) for code in codes):
                    raise OwnedPhaseFailure(name, codes, [logs / (name + '-' + str(i) + '.private.log') for i in range(len(children))])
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
    monitor = None
    try:
        for tests in protocol['CPU_contracts']:
            name = tests['name']; receipt_path = out / ('CPU-' + name + '.json')
            if not receipt_path.exists():
                run('CPU-' + name, [[protocol['python'], '-B', '-m', 'unittest', 'discover', '-q', '-s',
                    str(package / tests['directory']), '-p', tests['pattern']]], protocol['timeouts']['CPU_seconds'], [''])
                log = logs / ('CPU-' + name + '-0.private.log'); text = log.read_text()
                need(re.findall(r'\bRan (\d+) tests? in\b', text) == [str(tests['expected_tests'])]
                     and re.search(r'(?m)^OK\s*$', text), 'all_new_CPU_contract_cases_required')
                write(receipt_path, {'passed': True, 'tests': tests['expected_tests'], 'bundle_sha256': bundle_sha,
                    'log_sha256': sha(log), 'log_path': str(log)}, immutable=True)
            saved = read(receipt_path)
            need(saved['passed'] is True and saved['bundle_sha256'] == bundle_sha
                 and sha(saved['log_path']) == saved['log_sha256'], 'CPU_receipt_changed')
        # Data are already complete and frozen. There is no data preparation phase.
        final_path = out / 'private/protocol.frozen.json'
        if final_path.exists():
            protocol = read(final_path); verify_assets(protocol)
            selection = read(out / 'engineering/admission.json')
            need(selection['passed'] is True and protocol['admission']['receipt_sha256'] == sha(out / 'engineering/admission.json'),
                 'existing_admitted_recipe_changed')
            engineering = Path(selection['engineering_root'])
        else:
            selection = None
            for microbatch in protocol['batch_admission']['candidate_microbatches']:
                candidate = bind_runtime_protocol(protocol, source_protocol_path, microbatch, engineering=True)
                candidate_path = out / ('private/protocol.microbatch' + str(microbatch) + '.json')
                write(candidate_path, candidate, immutable=True); verify_assets(candidate)
                protocol_path = candidate_path
                engineering = out / 'engineering' / ('microbatch' + str(microbatch))
                try:
                    for arm in ARMS:
                        if checkpoint(engineering, arm, 2) is None:
                            status('39GiB-batch-preflight', microbatch_size=microbatch, **shared_capacity(candidate))
                            run('DDP-CP2-micro' + str(microbatch) + '-' + arm,
                                [train_command(candidate, candidate_path, engineering, arm, engineering=True)],
                                protocol['timeouts']['DDP_CP2_arm_seconds'], ['0,1,2,3'])
                    proof = paired_audit(candidate, engineering, 2, read(candidate['model_release'])['id'])
                    write(engineering / 'paired-CP2-audit.json', proof, immutable=True)
                    selection = {'passed': True, 'selected_microbatch': microbatch, 'accumulation': 4 // microbatch,
                        'global_batch': 16, 'memory_cap_gib': 39, 'engineering_root': str(engineering),
                        'paired_CP2_sha256': sha(engineering / 'paired-CP2-audit.json'), 'quality_read': False}
                    break
                except OwnedPhaseFailure as error:
                    # Correctness/test failures never silently change the batch size.
                    need(microbatch == 4 and error.is_oom(), 'non_OOM_or_microbatch2_admission_failure_requires_fix')
                    write(engineering / 'OOM-fallback.json', {'microbatch': 4, 'next_microbatch': 2,
                        'owned_exit_codes': error.codes, 'reason': 'measured_CUDA_OOM_only'}, immutable=True)
                    status('microbatch4-OOM-retrying-common-microbatch2', microbatch_size=2)
            need(selection is not None, 'one_common_real_batch_recipe_must_pass')
            write(out / 'engineering/admission.json', selection, immutable=True)
            admitted = {**selection, 'receipt_path': str(out / 'engineering/admission.json'),
                        'receipt_sha256': sha(out / 'engineering/admission.json')}
            frozen = bind_runtime_protocol(protocol, source_protocol_path, selection['selected_microbatch'], admission=admitted)
            write(final_path, frozen, immutable=True); protocol = read(final_path)
        protocol_path = final_path; release = verify_assets(protocol)
        status('paired-short-validation-passed-autostart-long', microbatch_size=protocol['training']['microbatch_size'],
               lora_rank=32, trainable_parameters=61194336, target_updates=1024)
        monitor_root = out / 'monitoring/swanlab'; monitor_root.mkdir(parents=True, exist_ok=True)
        monitor_log = (monitor_root / 'sidecar.private.log').open('ab', buffering=0)
        monitor_command = [protocol['python'], '-B', str(package / 'monitoring/sidecar.py'), '--run-root', str(out),
            '--state-dir', str(monitor_root), '--project', 'trace-vl-core', '--gpu-telemetry']
        monitor = subprocess.Popen(monitor_command, cwd=monitor_root, env=clean_env(protocol),
            stdin=subprocess.DEVNULL, stdout=monitor_log, stderr=subprocess.STDOUT, start_new_session=True)
        write(monitor_root / 'launch.json', {'pid': monitor.pid, 'command': monitor_command, 'owned': True,
            'started_unix': time.time(), 'source_sha256': sha(package / 'monitoring/sidecar.py')})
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
        retire_owned_training_cache(protocol, out)
        for arm in ARMS:
            base = [protocol['python'], '-B', str(evaluate), '--protocol', str(protocol_path), '--checkpoint',
                str(out / 'train' / arm / f'checkpoint-{target:06d}'), '--arm', arm, '--out', str(out / 'official' / arm), '--shards', '4']
            status('fresh-official-disk-preflight-' + arm, **official_disk_capacity(protocol, arm == ARMS[0]))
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
            'unrelated_processes_stopped': 0, 'shared_GPU_cap_GiB_per_rank': 39}, immutable=True)
        status('complete', passed=True)
    except BaseException as error:
        (out / 'private/controller-error.txt').write_text(traceback.format_exc())
        status('held', passed=False, error_type=type(error).__name__, hold_code=str(error) if isinstance(error, ValueError) else 'inspect_private_logs')
        raise
    finally:
        if monitor is not None:
            if monitor.poll() is None:
                monitor.terminate()
            try:
                monitor.wait(timeout=60)
            except subprocess.TimeoutExpired:
                need(os.getpgid(monitor.pid) == monitor.pid, 'owned_monitor_group_required')
                os.killpg(monitor.pid, signal.SIGKILL); monitor.wait(timeout=20)
            monitor_log.close()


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
