"""CPU-only immutable composition of3033 ordinary plus2 held OVO inputs.

No media generation, timestamp repair, models, scoring or source exclusion.
Source IDs, original paths and all raw artifacts stay in private A100 outputs.
"""
import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback

ANNOTATION_SHA = 'dc4a90daf26764dc8ab8b228ea4af864ba2ea50c2833ead8c9af6573f78ccf97'
ADAPTER_SHA = '3a5d0d6a3ec3a74a054873a3983bb94531fe2bc726e7ea27735cc43d1bae266f'
SOURCE_SNAPSHOT_SHA = '9df94ece5479088f63ab4ffba5bc379bf13f39e0706b2cf64d22835e67bb7958'
RUNTIME_MANIFEST_SHA = 'c2cd5de64bdb9e55091f890877e98110d5633b28c5077a5c8a4d0ec2175a0bde'
PROTOCOL_SHA = 'aaea8fa65b956f931d27608101fee6c49ee17182b6dce73c54e0547c750b1d98'
ORDINARY_PRODUCER_SHA = 'fe2856170b0b56f0b09880e524c4c5649d95803529194bcb1d850c170a985e25'
ORDINARY_CLOCK_SHA = 'ab2d6888c2c235b3d97564b7ab762adb03a1ff3b18d4636f955bb89ceb7ec6f2'
HELD_RECEIPT_SHA = '438731ee1f77d8a6dc74e85c2d55863bbab2a430b87aa2a417c172b6482846bd'
HELD_CLOCK_SHA = '68bf8fa04c61f2dff904a1400122ced2cfbfd95235ec8475ab7b92782bca79b4'
HELD_CLOCK = '/data/yyy/tracevl-runs/official-ovo-held-clock-admission-20261202-001/export/clock-admission.json'
CORE_POLICY = 'ovo-literal-moviepy-prefix-encoded-clock-v1'
INPUT_POLICY = 'ovo-exact-two-held-literal-MoviePy-input-attempt-v2'


def need(value, code):
    if not value:
        raise ValueError(code)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def immutable(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, indent=2, allow_nan=False) + '\n'
    if path.exists():
        need(path.read_text() == raw, 'immutable_composition_bytes_changed')
    else:
        with path.open('x') as handle:
            handle.write(raw)


def status(out, phase, **extra):
    value = {'phase': phase, 'updated_unix': time.time(), 'models_or_GPUs_used': False,
             'benchmark_quality_scored': False, **extra}
    target = out / 'status.json'
    temporary = target.with_name(target.name + '.partial')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(target)
    print(json.dumps(value), flush=True)


def verify_source_package(root, expected=None):
    manifest = read(root / 'source-manifest.json')
    need(manifest.get('source_only') is True and manifest.get('files'), 'complete_source_only_manifest_required')
    need(expected is None or sha(root / 'source-manifest.json') == expected, 'frozen_runtime_source_manifest_changed')
    for name, fingerprint in manifest['files'].items():
        need(Path(name).name == name and sha(root / name) == fingerprint, 'source_package_bytes_changed')
    return sha(root / 'source-manifest.json')


def runtime_api(root, protocol_path):
    verify_source_package(root, RUNTIME_MANIFEST_SHA)
    need(sha(protocol_path) == PROTOCOL_SHA, 'frozen_external_runtime_protocol_changed')
    for name in ('common', 'descriptor'):
        previous = sys.modules.get(name)
        need(previous is None or Path(previous.__file__).resolve().parent == root, 'another_runtime_helper_already_imported')
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location('common', root / 'common.py')
    common = importlib.util.module_from_spec(spec)
    sys.modules['common'] = common
    spec.loader.exec_module(common)
    spec = importlib.util.spec_from_file_location('descriptor', root / 'descriptor.py')
    descriptor = importlib.util.module_from_spec(spec)
    sys.modules['descriptor'] = descriptor
    spec.loader.exec_module(descriptor)
    protocol, package_sha = common.authenticate(protocol_path)
    need(package_sha == RUNTIME_MANIFEST_SHA
         and set(protocol['allowed_clock_admission_sha256']) == {ORDINARY_CLOCK_SHA, HELD_CLOCK_SHA},
         'exact_new_and_held_clock_registry_required')
    return descriptor, protocol


def receipt_and_snapshot(root, *, held):
    live = root / 'status.json'
    value = read(live)
    name = value.get('receipt_filename')
    need(isinstance(name, str) and re.fullmatch(r'production-receipt-[a-f0-9]{64}\.json', name),
         'actual_production_receipt_pointer_required')
    path = root / 'export' / name
    fingerprint = sha(path)
    need(fingerprint == value.get('receipt_sha256') and (not held or fingerprint == HELD_RECEIPT_SHA),
         'actual_production_receipt_bytes_changed')
    receipt = read(path)
    need(path.stem == 'production-receipt-' + digest(receipt)
         and receipt.get('complete_population_retained') is True and receipt.get('anonymous') is True
         and receipt.get('policy') == CORE_POLICY and receipt.get('source_or_decision_exclusions') == 0
         and receipt.get('original_source_holds_waived') is False and receipt.get('models_or_GPUs_used') is False
         and receipt.get('official_quality_result') is False
         and receipt.get('population', {}).get('counts', {}).get('decisions') == 3035
         and receipt.get('population', {}).get('counts', {}).get('sources') == 644,
         'complete_unchanged_released_population_receipt_required')
    expected = {'qualified': 2, 'pending_not_run': 3033} if held else {'qualified': 3033, 'pending_original_source_hold': 2}
    need(receipt.get('status_counts') == value.get('status_counts') == expected
         and receipt.get('all_official_clips_qualified') is False, 'full_ordinary_or_two_held_inputs_not_complete')
    if held:
        need(receipt.get('input_admission_policy') == INPUT_POLICY and receipt.get('target_inputs_qualified') is True
             and receipt.get('target_decisions') == 2 and receipt.get('original_census_unchanged') is True
             and receipt.get('original_source_PTS_qualification_granted') is False
             and receipt.get('admission_sha256') == HELD_CLOCK_SHA, 'exact_prospective_held_input_policy_required')
    else:
        need(receipt.get('all_ordinary_source_clips_qualified') is True
             and receipt.get('ordinary_source_decisions') == 3033
             and receipt.get('producer_sha256') == ORDINARY_PRODUCER_SHA
             and receipt.get('admission_sha256') == ORDINARY_CLOCK_SHA,
             'exact_full3033_ordinary_input_receipt_required')
    binding_path = root / 'private/production-binding.private.json'
    binding = read(binding_path)
    need(digest(binding) == receipt.get('binding_sha256') and binding.get('annotation_sha256') == ANNOTATION_SHA
         and binding.get('source_snapshot_sha256') == SOURCE_SNAPSHOT_SHA
         and all(binding.get(key) == receipt.get(key) for key in ('producer_sha256', 'admission_sha256', 'runtime_id')),
         'private_production_binding_differs')
    snapshots = [path for path in (root / 'private').glob('decisions-*.private.json')
                 if sha(path) == receipt.get('private_decision_snapshot_sha256')]
    need(len(snapshots) == 1, 'exact_private_decision_snapshot_required')
    snapshot = read(snapshots[0])
    need(snapshots[0].stem == 'decisions-' + digest(snapshot) + '.private'
         and len(snapshot) == 3035 and Counter(row.get('status') for row in snapshot.values()) == expected,
         'private_snapshot_coverage_or_statuses_differ')
    return receipt, binding, snapshot, {'status_sha256': sha(live), 'receipt_path': str(path),
        'receipt_sha256': fingerprint, 'binding_sha256': sha(binding_path), 'snapshot_sha256': sha(snapshots[0])}


def validate_partition(ids, ordinary, held):
    expected = set(ids)
    need(len(ids) == len(expected) == 3035 and set(ordinary) == set(held) == expected,
         'exact3035_original_decision_IDs_required')
    a = {key for key, value in ordinary.items() if value.get('status') == 'qualified'}
    b = {key for key, value in held.items() if value.get('status') == 'qualified'}
    need(len(a) == 3033 and len(b) == 2 and not a & b and a | b == expected
         and {key for key, value in ordinary.items() if value.get('status') == 'pending_original_source_hold'} == b
         and {key for key, value in held.items() if value.get('status') == 'pending_not_run'} == a,
         'ordinary_and_held_partitions_are_not_exact_complements')
    return a, b


def load_population(adapter_root, annotation):
    need(sha(adapter_root / 'protocol.py') == ADAPTER_SHA and sha(annotation) == ANNOTATION_SHA,
         'pinned_public_adapter_or_annotation_changed')
    spec = importlib.util.spec_from_file_location('composition_pinned_OVO_protocol', adapter_root / 'protocol.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    population = module.OVOProtocol(adapter_root / 'upstream').load_pinned_population(annotation)
    need(len(population.decisions) == 3035, 'full_released_population_required')
    return population


def source_snapshot(census):
    paths = [path for path in (census / 'private/snapshots').glob('*/sources.private.json') if sha(path) == SOURCE_SNAPSHOT_SHA]
    need(len(paths) == 1, 'original644_source_snapshot_required')
    rows = read(paths[0])['sources']
    mapping = {row['source']: row for row in rows}
    need(len(rows) == len(mapping) == 644, 'original644_source_coverage_differs')
    return mapping


def locate_clock(cpu, binding, held):
    candidates = [Path(HELD_CLOCK)] if held else sorted(cpu.glob('clock-admission-*/export/clock-admission.json'))
    matches = [path for path in candidates if path.is_file() and sha(path) == binding['admission_sha256']]
    need(matches, 'exact_registered_production_clock_receipt_missing')
    path = matches[0]
    clock = read(path)
    need(clock.get('complete') is True and clock.get('passed') is True
         and clock.get('runtime', {}).get('id') == binding['runtime_id']
         and clock.get('source_files', {}).get('produce_official_moviepy_a100.py') == binding['producer_sha256'],
         'production_clock_runtime_or_actual_creator_differs')
    return path, clock


def unit_work(root, decision, source, binding, clock):
    source_root = Path(binding['source_root']).resolve()
    original = (source_root / decision.video).resolve()
    need(original.is_relative_to(source_root), 'original_source_path_escaped_root')
    clip = root / 'clips' / decision.clip_filename
    expected = {'decision_id': decision.decision_id, 'source': str(original), 'source_stat': source['source_stat'],
        'source_sha256': source['source_sha256'], 'annotation_time': decision.annotation_time,
        'destination': str(clip), 'runtime': clock['runtime'],
        'ffmpeg': clock['tools']['ffmpeg']['path'], 'ffprobe': clock['tools']['ffprobe']['path']}
    folder = root / 'private/units' / digest(expected)
    need(folder.resolve().is_relative_to(root.resolve()), 'private_production_unit_escaped_root')
    job_path = folder / 'job.private.json'
    job = read(job_path)
    need(set(job) == set(expected) | {'reserve_free_bytes'} and all(job[key] == value for key, value in expected.items())
         and type(job['reserve_free_bytes']) is int and job['reserve_free_bytes'] > 0,
         'actual_source_time_clip_or_job_identity_differs')
    candidates = []
    for attempt in sorted(folder.glob('attempt-*')):
        receipt_path = attempt / 'work/clip-receipt.private.json'
        if not receipt_path.is_file():
            continue
        receipt = read(receipt_path)
        if (receipt.get('source_sha256') == source['source_sha256']
                and receipt.get('annotation_time') == decision.annotation_time
                and receipt.get('runtime_id') == binding['runtime_id']
                and receipt.get('independent_full_decode_passed') is True):
            candidates.append((receipt_path.parent, receipt))
    need(candidates and len({digest(value) for _path, value in candidates}) == 1,
         'unique_equivalent_sealed_clip_receipt_required')
    return clip, candidates[0][0], candidates[0][1], sha(job_path)


def validate_descriptor_binding(value, decision, clip, work, clock_path, producer, receipt):
    need(value.get('purpose') == 'benchmark' and value.get('decision_id') == decision.decision_id
         and value.get('producer_sha256') == value.get('clip_creation_source_sha256') == producer
         and value['artifacts']['clip']['path'] == str(clip.resolve())
         and value['artifacts']['receipt']['path'] == str((work / 'clip-receipt.private.json').resolve())
         and value['artifacts']['clock_admission']['path'] == str(clock_path.resolve())
         and value['artifacts']['clip']['sha256'] == receipt['encoded_sha256'], 'resumed_descriptor_binding_differs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-dir', type=Path, default=Path('/data/yyy/tracevl-official-full-history-admission-20261203-001/benchmarks/official_full_history_runner_20261203'))
    parser.add_argument('--protocol', type=Path, default=Path('/data/yyy/tracevl-runs/official-full-history-admission-control-20261203-001/runtime-config.json'))
    parser.add_argument('--ordinary-root', type=Path, default=Path('/nas-data/vlm/yyy/tracevl-official-inputs/ovo-moviepy-20261203-001'))
    parser.add_argument('--held-root', type=Path, default=Path('/data/yyy/tracevl-runs/official-ovo-held-moviepy-inputs-20261202-001'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cpu-control', type=Path, default=Path('/data/yyy/tracevl-runs/official-eval-cpu-20261203-001'))
    parser.add_argument('--census', type=Path, default=Path('/data/yyy/tracevl-runs/official-ovo-source-qualification-20261201-001'))
    parser.add_argument('--adapter-dir', type=Path, default=Path('/data/yyy/tracevl-official-protocol-prep-20261201-001/source/ovo'))
    parser.add_argument('--annotation', type=Path, default=Path('/nas-data/vlm/data/OVO_Bench/ovo_bench_new.json'))
    args = parser.parse_args()
    os.umask(0o077)
    need(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU_only_composition_required')
    out = args.out.resolve()
    roots = [args.ordinary_root.resolve(), args.held_root.resolve(), args.runtime_dir.resolve(), args.census.resolve()]
    need(all(not out.is_relative_to(root) and not root.is_relative_to(out) for root in roots), 'separate_composition_output_required')
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = (out / '.compose.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        own_sha = verify_source_package(Path(__file__).resolve().parent)
        api, protocol = runtime_api(args.runtime_dir.resolve(), args.protocol)
        _ordinary_receipt, ordinary_binding, ordinary, ordinary_evidence = receipt_and_snapshot(args.ordinary_root.resolve(), held=False)
        _held_receipt, held_binding, held, held_evidence = receipt_and_snapshot(args.held_root.resolve(), held=True)
        population = load_population(args.adapter_dir, args.annotation)
        ids = [decision.decision_id for decision in population.decisions]
        ordinary_ids, held_ids = validate_partition(ids, ordinary, held)
        sources = source_snapshot(args.census)
        ordinary_clock_path, ordinary_clock = locate_clock(args.cpu_control, ordinary_binding, False)
        held_clock_path, held_clock = locate_clock(args.cpu_control, held_binding, True)
        binding = {'schema': 'immutable-OVO3035-input-composition-v1', 'source_manifest_sha256': own_sha,
            'runtime_manifest_sha256': RUNTIME_MANIFEST_SHA, 'protocol_sha256': sha(args.protocol),
            'annotation_sha256': ANNOTATION_SHA, 'adapter_sha256': ADAPTER_SHA,
            'ordinary_root': str(args.ordinary_root.resolve()), 'held_root': str(args.held_root.resolve()),
            'ordinary': ordinary_evidence, 'held': held_evidence, 'source_snapshot_sha256': SOURCE_SNAPSHOT_SHA,
            'clock_receipts_sha256': [sha(ordinary_clock_path), sha(held_clock_path)]}
        immutable(out / 'private/composition-binding.json', binding)
        status(out, 'composing', total=3035, ordinary=3033, held=2, completed=0)
        entries, audit = [], []
        for index, decision in enumerate(population.decisions, 1):
            ordinary_side = decision.decision_id in ordinary_ids
            root, source_binding, clock_path, clock, snapshot = (
                args.ordinary_root.resolve(), ordinary_binding, ordinary_clock_path, ordinary_clock, ordinary
            ) if ordinary_side else (args.held_root.resolve(), held_binding, held_clock_path, held_clock, held)
            need(ordinary_side or decision.decision_id in held_ids, 'unregistered_decision_side')
            source = sources[decision.video]
            need(source['status'] == ('passed' if ordinary_side else 'held'), 'original_source_hold_partition_changed')
            clip, work, receipt, job_sha = unit_work(root, decision, source, source_binding, clock)
            row = snapshot[decision.decision_id]
            need(row.get('status') == 'qualified' and row.get('encoded_bytes') == receipt['encoded_bytes']
                 and row.get('frames') == receipt['encoded_frame_count']
                 and row.get('seconds') == receipt['whole_encoded_prefix_query_clock'], 'qualified_snapshot_clip_metrics_differ')
            path = out / 'private/descriptors' / (hashlib.sha256(decision.decision_id.encode()).hexdigest() + '.json')
            pending = path.with_name(path.name + '.validation-private.json')
            if path.exists():
                descriptor, _metadata, _plan, clocks = api.load_descriptor(path, protocol)
            elif pending.exists():
                descriptor, _metadata, _plan, clocks = api.load_descriptor(pending, protocol)
                validate_descriptor_binding(descriptor, decision, clip, work, clock_path, source_binding['producer_sha256'], receipt)
                immutable(path, descriptor)
            else:
                descriptor = api.seal_descriptor(clip=clip, work=work, admission=clock_path,
                    producer_sha256=source_binding['producer_sha256'], decision_id=decision.decision_id,
                    purpose='benchmark', out=path, protocol=protocol)
                clocks = receipt
            validate_descriptor_binding(descriptor, decision, clip, work, clock_path, source_binding['producer_sha256'], receipt)
            need(clocks['annotation_time'] == decision.annotation_time
                 and clocks['requested_ceil_seconds'] == decision.requested_clip_end, 'unchanged_decision_cutoff_required')
            entries.append({'decision_id': decision.decision_id, 'path': str(path), 'sha256': sha(path)})
            audit.append({'decision_id': decision.decision_id, 'side': 'ordinary' if ordinary_side else 'held',
                          'job_sha256': job_sha, 'core_receipt_sha256': sha(work / 'clip-receipt.private.json'),
                          'descriptor_sha256': sha(path)})
            if index == 1 or index % 50 == 0 or index == 3035:
                status(out, 'composing', total=3035, completed=index)
        need(len(entries) == len({entry['decision_id'] for entry in entries}) == 3035
             and {entry['decision_id'] for entry in entries} == set(ids), 'complete3035_descriptor_coverage_required')
        immutable(out / 'private/unit-provenance.json', audit)
        manifest = {'schema': 'official-ovo-encoded-input-manifest-v1', 'complete': True,
                    'annotation_sha256': ANNOTATION_SHA, 'descriptors': entries}
        manifest['id'] = digest(manifest)
        manifest_path = out / 'inputs.private.json'
        immutable(manifest_path, manifest)
        anonymous = {'complete': True, 'passed': True, 'ordinary_decisions': 3033, 'held_decisions': 2,
            'all_original_decisions_retained': 3035, 'input_manifest_sha256': sha(manifest_path),
            'composition_binding_sha256': sha(out / 'private/composition-binding.json'),
            'unit_provenance_sha256': sha(out / 'private/unit-provenance.json'),
            'runtime_manifest_sha256': RUNTIME_MANIFEST_SHA, 'protocol_sha256': PROTOCOL_SHA,
            'original_source_holds_waived': False, 'source_or_decision_exclusions': 0,
            'media_or_timestamps_rewritten': False, 'models_or_GPUs_used': False, 'benchmark_quality_scored': False,
            'raw_QA_sourceIDs_paths_exported': False}
        immutable(out / 'export/composition-receipt.json', anonymous)
        status(out, 'complete', passed=True, completed=3035, input_manifest_sha256=sha(manifest_path))
    except BaseException as error:
        private = out / 'private'
        private.mkdir(exist_ok=True)
        (private / 'composition-error.txt').write_text(traceback.format_exc())
        code = str(error) if type(error) is ValueError and re.fullmatch(r'[A-Za-z0-9_]+', str(error)) else 'inspect_private_composition_error'
        status(out, 'held', passed=False, hold_code=code, error_type=type(error).__name__)
        raise


if __name__ == '__main__':
    main()
