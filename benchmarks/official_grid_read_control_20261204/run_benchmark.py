"""GG supplemental3035 raw inference; unchanged public inputs and prompts."""
import argparse
import fcntl
import hashlib
import importlib.util
from pathlib import Path
import sys
import time

from controller import (ADAPTER, ADAPTER_SHA, ANNOTATION, ANNOTATION_SHA, GG_POLICY, MANIFEST,
                        MANIFEST_SHA, OLD_OUT, digest, need, read, sha, validate_admission, write)
from grid_common import authenticate, verify_external


def population():
    need(sha(ADAPTER / 'protocol.py') == ADAPTER_SHA and sha(ANNOTATION) == ANNOTATION_SHA,
         'unchanged_pinned_OVO_adapter_and_annotations_required')
    spec = importlib.util.spec_from_file_location('GG_supplement_pinned_OVO_protocol', ADAPTER / 'protocol.py')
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


def validate_run(value, package_sha, protocol_sha, admission_sha, ids):
    need(value.get('id') == digest({key: item for key, item in value.items() if key != 'id'})
         and value.get('policy') == GG_POLICY and value.get('subject') == 'grid_grid'
         and value.get('package_sha256') == package_sha and value.get('protocol_sha256') == protocol_sha
         and value.get('admission_sha256') == admission_sha and value.get('ids') == ids
         and value.get('input_manifest_sha256') == MANIFEST_SHA
         and value.get('supplemental_after_prior_scores_seen') is True, 'same_frozen_GG_run_identity_required')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('protocol', 'admission', 'admission-sha256', 'out', 'feature-cache'):
        parser.add_argument('--' + name, required=True)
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
    need(sha(args.admission) == args.admission_sha256, 'actual_GG_TRAIN_admission_bytes_changed')
    validate_admission(read(args.admission), package_sha, sha(args.protocol))
    _adapter, dataset = population()
    descriptors = inputs(dataset)
    ids = [decision.decision_id for decision in dataset.decisions]
    identity = {'policy': GG_POLICY, 'subject': 'grid_grid', 'ids': ids, 'package_sha256': package_sha,
        'protocol_sha256': sha(args.protocol), 'admission_sha256': sha(args.admission),
        'input_manifest_sha256': MANIFEST_SHA, 'feature_cache': str((OLD_OUT / 'features').resolve()),
        'grid_checkpoint_complete_sha256': protocol['grid_complete_sha256'],
        'grid_parameter_sha256': protocol['grid_parameter_sha256'],
        'annotation_sha256': ANNOTATION_SHA, 'adapter_sha256': ADAPTER_SHA,
        'supplemental_after_prior_scores_seen': True, 'new_training': False,
        'generation': 'exact unchanged official prompt; raw full-vocabulary greedy8; no cleanup or forced options',
        'read_geometry': {'native_prefix': 'all', 'mode': 'grid', 'pool_grid': [4, 4], 'recent_dense_steps': 2},
        'actual_frame_budget': 'same capped distinct4..128 frames as saved GF; no sampling change',
        'decode_timeout_seconds': 1800, 'requires_existing_dense_cache_hit': True}
    identity['id'] = digest(identity)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run_path = out / 'run.json'
    if args.publish_only:
        write(run_path, identity, immutable=True)
        return
    # Controller publishes this once before any GPU child starts. No concurrent
    # writers or empty-run publication race is permitted between shards.
    need(run_path.is_file() and read(run_path) == identity, 'controller_must_prepublish_complete_GG_run')
    validate_run(read(run_path), package_sha, sha(args.protocol), sha(args.admission), ids)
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
                     and saved.get('feature_cache', {}).get('hit') == 1
                     and saved.get('feature_cache', {}).get('write') == 0, 'resumed_GG_unit_identity_or_cache_differs')
            else:
                pending.append((decision, path))
        if not pending:
            return
        from grid_runtime import GridRuntime
        runtime = GridRuntime(protocol, args.feature_cache, device=args.device, engineering=False)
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
                runtime.torch.cuda.synchronize(runtime.bb.device)
                began = time.monotonic()
                result = runtime.generate(request)
                runtime.torch.cuda.synchronize(runtime.bb.device)
                finished = time.monotonic()
                need(result['feature_cache']['hit'] == 1 and result['feature_cache']['write'] == 0,
                     'GG_benchmark_must_reuse_existing_warm_dense_features')
                write(path, {'run': identity['id'], **result,
                    'timing': {'warm_request_end_to_end_seconds': finished - began,
                        'includes_clip_hash_metadata_feature_load_prefix_and_LM_generation': True,
                        'excludes_model_initialization_and_queue_wait': True}}, immutable=True)
                print(__import__('json').dumps({'subject': 'grid_grid', 'shard': args.shard,
                    'completed_one': True, 'cache_hit': 1, 'cache_write': 0,
                    'prefix_tokens': result['architecture']['prefix_tokens'], 'warm_seconds': finished - began}), flush=True)
        finally:
            runtime.close()


if __name__ == '__main__':
    main()
