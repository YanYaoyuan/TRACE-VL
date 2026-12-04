"""Full/recent raw3035 inference with the same grid256 and dense cached inputs."""
import argparse
import fcntl
import hashlib
import importlib.util
from pathlib import Path
import sys
import time

from controller import (ADAPTER, ADAPTER_SHA, ANNOTATION, ANNOTATION_SHA, MANIFEST,
                        MANIFEST_SHA, OLD_OUT, SUBJECTS, TRIAD_RUN_POLICY, digest,
                        need, read, sha, validate_admission, write)
from triad_common import authenticate, verify_external


def population():
    need(sha(ADAPTER / 'protocol.py') == ADAPTER_SHA and sha(ANNOTATION) == ANNOTATION_SHA,
         'unchanged_pinned_OVO_adapter_and_annotations_required')
    spec = importlib.util.spec_from_file_location('history_triad_pinned_OVO_protocol', ADAPTER / 'protocol.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, module.OVOProtocol(ADAPTER / 'upstream').load_pinned_population(ANNOTATION)


def inputs(dataset):
    need(sha(MANIFEST) == MANIFEST_SHA, 'same_completed3035_input_manifest_required')
    value = read(MANIFEST)
    entries = value.get('descriptors', [])
    ids = [decision.decision_id for decision in dataset.decisions]
    mapping = {entry['decision_id']: entry for entry in entries}
    need(value.get('schema') == 'official-ovo-encoded-input-manifest-v1' and value.get('complete') is True
         and value.get('id') == digest({key: item for key, item in value.items() if key != 'id'})
         and len(ids) == len(set(ids)) == len(entries) == len(mapping) == 3035 and set(mapping) == set(ids),
         'all_original3035_encoded_input_descriptors_required')
    for entry in entries:
        need(set(entry) == {'decision_id', 'path', 'sha256'} and sha(entry['path']) == entry['sha256'],
             'same_immutable_descriptor_bytes_required')
    return mapping


def validate_run(value, package_sha, protocol_sha, admission_sha, ids, arm, baseline_sha=None):
    need(arm in SUBJECTS and value.get('id') == digest({key: item for key, item in value.items() if key != 'id'})
         and value.get('policy') == TRIAD_RUN_POLICY and value.get('arm') == arm
         and value.get('subject') == SUBJECTS[arm]
         and value.get('package_sha256') == package_sha and value.get('protocol_sha256') == protocol_sha
         and value.get('admission_sha256') == admission_sha and value.get('ids') == ids
         and value.get('input_manifest_sha256') == MANIFEST_SHA
         and value.get('posthoc_supplemental_control') is True
         and value.get('new_training') is False
         and (baseline_sha is None or value.get('baseline_snapshot_sha256') == baseline_sha),
         'same_frozen_history_triad_run_identity_required')


def validate_full_replay(result, previous):
    """No gold/scorer access: require exactly the already frozen GF generation."""
    fields = {'token_ids', 'response', 'eos', 'truncated', 'stop_reason', 'stop_token_id', 'predicted_tokens', 'max_new_tokens'}
    need(isinstance(result.get('request_id'), str) and bool(result['request_id'])
         and isinstance(result.get('raw_response'), str)
         and isinstance(result.get('generation'), dict) and fields <= set(result['generation'])
         and isinstance(result['generation'].get('token_ids'), list)
         and type(result['generation'].get('eos')) is bool
         and type(result['generation'].get('truncated')) is bool
         and isinstance(result.get('descriptor_sha256'), str) and bool(result['descriptor_sha256'])
         and isinstance(result.get('observation'), dict) and bool(result['observation'])
         and isinstance(result.get('encoded_clocks'), dict) and bool(result['encoded_clocks'])
         and result.get('request_id') == previous.get('request_id')
         and result.get('raw_response') == previous.get('raw_response')
         and result.get('generation') == previous.get('generation')
         and result.get('descriptor_sha256') == previous.get('descriptor_sha256')
         and result.get('encoded_clocks') == previous.get('encoded_clocks')
         and result.get('observation') == previous.get('observation'),
         'full_timed_replay_must_exactly_match_saved_GF_generation_and_inputs')


def require_full_replay(result, baseline):
    filename = hashlib.sha256(result['request_id'].encode()).hexdigest() + '.json'
    previous = OLD_OUT / 'grid_full/questions' / filename
    need(sha(previous) == baseline['old9105']['subjects']['grid_full']['units'].get(filename),
         'immutable_saved_GF_unit_changed')
    validate_full_replay(result, read(previous))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('protocol', 'admission', 'admission-sha256', 'out', 'feature-cache', 'baseline-snapshot'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--arm', choices=tuple(SUBJECTS), required=True)
    parser.add_argument('--shards', type=int, default=4)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--publish-only', action='store_true')
    args = parser.parse_args()
    protocol, package_sha = authenticate(args.protocol)
    verify_external()
    need(args.shards == 4 and args.shard in range(4)
         and Path(args.feature_cache).resolve() == (OLD_OUT / 'features').resolve(),
         'same_old_dense_features_and_four_shards_required')
    need(sha(args.admission) == args.admission_sha256, 'actual_arm_TRAIN_admission_bytes_changed')
    validate_admission(read(args.admission), package_sha, sha(args.protocol), args.arm)
    baseline_path = Path(args.baseline_snapshot)
    need(baseline_path.resolve() == (Path(args.out).resolve().parent / 'private/baseline-hashes.json'),
         'controller_published_baseline_snapshot_required')
    baseline = read(baseline_path)
    need(set(baseline) == {'old9105', 'GG'}
         and baseline['old9105'].get('input_manifest_sha256') == MANIFEST_SHA
         and len(baseline['old9105']['subjects']['grid_full']['units']) == 3035
         and len(baseline['GG']['units']) == 3035,
         'all_old9105_and_completed_GG3035_snapshot_required')
    _adapter, dataset = population()
    descriptors = inputs(dataset)
    ids = [decision.decision_id for decision in dataset.decisions]
    identity = {'policy': TRIAD_RUN_POLICY, 'arm': args.arm, 'subject': SUBJECTS[args.arm],
        'ids': ids, 'package_sha256': package_sha, 'protocol_sha256': sha(args.protocol),
        'admission_sha256': sha(args.admission), 'baseline_snapshot_sha256': sha(baseline_path),
        'input_manifest_sha256': MANIFEST_SHA, 'feature_cache': str((OLD_OUT / 'features').resolve()),
        'grid_checkpoint_complete_sha256': protocol['grid_complete_sha256'],
        'grid_parameter_sha256': protocol['grid_parameter_sha256'],
        'annotation_sha256': ANNOTATION_SHA, 'adapter_sha256': ADAPTER_SHA,
        'posthoc_supplemental_control': True, 'new_training': False,
        'generation': 'exact unchanged official prompt; raw full-vocabulary greedy8; no cleanup or forced options',
        'read_geometry': protocol['geometry'][args.arm],
        'actual_frame_budget': 'same acquired capped distinct4..128 frames as saved GF; selected LM blocks recorded per question',
        'decode_timeout_seconds': 1800, 'requires_existing_dense_cache_hit': True,
        'full_timed_exact_saved_GF_replay_required': args.arm == 'full',
        'timing_scope': 'same GG warm request scope; outer descriptor precheck excluded; GPU synchronized'}
    identity['id'] = digest(identity)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run_path = out / 'run.json'
    if args.publish_only:
        write(run_path, identity, immutable=True)
        return
    # One CPU publisher creates the complete identity before any GPU shard.
    need(run_path.is_file() and read(run_path) == identity, 'controller_must_prepublish_complete_triad_run')
    validate_run(read(run_path), package_sha, sha(args.protocol), sha(args.admission), ids, args.arm, sha(baseline_path))
    units = out / 'questions'
    units.mkdir(exist_ok=True)
    with (out / f'.shard-{args.shard}.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = []
        for decision in dataset.decisions[args.shard::4]:
            path = units / (hashlib.sha256(decision.decision_id.encode()).hexdigest() + '.json')
            if path.exists():
                saved = read(path)
                need(saved.get('run') == identity['id'] and saved.get('request_id') == decision.decision_id
                     and saved.get('descriptor_sha256') == descriptors[decision.decision_id]['sha256']
                     and saved.get('history_read', {}).get('arm') == args.arm
                     and saved.get('feature_cache', {}).get('hit') == 1
                     and saved.get('feature_cache', {}).get('write') == 0, 'resumed_triad_unit_identity_or_cache_differs')
                if args.arm == 'full':
                    require_full_replay(saved, baseline)
            else:
                pending.append((decision, path))
        if not pending:
            return
        from triad_runtime import TriadRuntime
        runtime = TriadRuntime(protocol, args.arm, args.feature_cache, device=args.device, engineering=False)
        try:
            descriptor_api = runtime.frozen['descriptor']
            for decision, path in pending:
                entry = descriptors[decision.decision_id]
                descriptor, _metadata, _plan, clocks = descriptor_api.load_descriptor(entry['path'], runtime.protocol)
                need(descriptor['purpose'] == 'benchmark' and descriptor['decision_id'] == decision.decision_id
                     and clocks['annotation_time'] == decision.annotation_time
                     and clocks['requested_ceil_seconds'] == decision.requested_clip_end,
                     'same_original_decision_and_MoviePy_prefix_required')
                request = {'request_id': decision.decision_id, 'prompt': decision.prompt,
                           'qualified_clip': entry['path'], 'role': 'short'}
                # EXACT existing GG scope: outer precheck above is excluded;
                # generate's own descriptor/cache/prefix/LM work is included.
                runtime.torch.cuda.synchronize(runtime.bb.device)
                began = time.monotonic()
                result = runtime.generate(request)
                runtime.torch.cuda.synchronize(runtime.bb.device)
                finished = time.monotonic()
                need(result['feature_cache']['hit'] == 1 and result['feature_cache']['write'] == 0,
                     'triad_benchmark_must_reuse_existing_warm_dense_features')
                if args.arm == 'full':
                    require_full_replay(result, baseline)  # outside measured request
                write(path, {'run': identity['id'], **result,
                    'timing': {'warm_request_end_to_end_seconds': finished - began,
                        'includes_clip_hash_metadata_feature_load_prefix_and_LM_generation': True,
                        'excludes_model_initialization_and_queue_wait': True}}, immutable=True)
                print(__import__('json').dumps({'subject': SUBJECTS[args.arm], 'shard': args.shard,
                    'completed_one': True, 'cache_hit': 1, 'cache_write': 0,
                    'prefix_tokens': result['architecture']['prefix_tokens'], 'warm_seconds': finished - began}), flush=True)
        finally:
            runtime.close()


if __name__ == '__main__':
    main()
