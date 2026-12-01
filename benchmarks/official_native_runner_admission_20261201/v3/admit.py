"""Bounded A100 engineering admission of the existing thin native adapter.

No benchmark annotation, gold answer, training loss, optimizer or quality score.
Run only on A100 after source review; importing this file starts no GPU work.
"""
from __future__ import annotations

import argparse
import ast
import csv
from dataclasses import replace
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback

STUDY = Path('/data/yyy/tracevl-runs/native-calibration-20261201-001')
COMMON = Path('/data/yyy/tracevl-runs/native-path-20261201-001/train/full/checkpoint-000256')
MODEL = '/data/yyy/tracevl-data/core-pool-probe-2efc7cc/model'
RELEASE = '9413fbae7eb67a9a76ba33e20e33fa84f5b4d1323c20db6a490f28d854e84d28'
CORE_FIELDS = ('token_ids', 'response', 'eos', 'truncated', 'stop_reason', 'stop_token_id',
               'predicted_tokens', 'max_new_tokens')
STAGES = frozenset(('preflight', 'output-created', 'fixture-build', 'fixture-qualified',
    'prompt-bind', 'gpu-preimport-gate', 'subject-start', 'runtime-construction',
    'runtime-loaded', 'direct-prepare', 'direct-generation', 'wrapper-cold',
    'prefix-parity', 'wrapper-warm', 'warm-parity', 'repeat-isolation',
    'shared-cache', 'subject-complete', 'receipt-write', 'complete'))
_OUTPUT = None
_STAGE = {'stage': 'preflight', 'subject': None, 'case': None}
_STARTED = time.monotonic()


def stage(name, subject=None, case=None):
    """Emit only fixed enum values, never paths, prompts or model output."""
    global _STAGE
    if (name not in STAGES or subject not in (None, 'none', 'conserved')
            or case not in (None, 'mc', 'number', 'yesno', 'free64')):
        raise ValueError('invalid_public_stage_enum')
    _STAGE = {'stage': name, 'subject': subject, 'case': case}
    public = {'event': 'engineering_stage', **_STAGE,
              'elapsed_seconds': round(time.monotonic() - _STARTED, 3)}
    print(json.dumps(public), flush=True)
    if _OUTPUT is not None:
        (_OUTPUT / 'execution-stage-public.json').write_text(json.dumps(public, indent=2) + '\n')


def safe_failure(error):
    """No exception message, source line or absolute path enters this result."""
    frames = traceback.extract_tb(error.__traceback__)
    stack = []
    for frame in frames[-24:]:
        basename = Path(frame.filename).name
        function = frame.name
        stack.append({'source_basename': re.sub(r'[^A-Za-z0-9_.-]', '_', basename)[:100],
            'function': re.sub(r'[^A-Za-z0-9_.<>-]', '_', function)[:100], 'line': int(frame.lineno)})
    return {'complete': True, 'passed': False, 'error_type': type(error).__name__,
        'error_code': 'private_detail_not_exported', 'last_execution_stage': dict(_STAGE),
        'sanitized_source_stack': stack, 'quality_scored': False, 'official_ready': False}


def persist_failure(error):
    public = safe_failure(error)
    if _OUTPUT is not None:
        try:
            write(_OUTPUT / 'PRIVATE-failure.json', {'PRIVATE_A100_ONLY': True,
                'last_execution_stage': dict(_STAGE), 'error_type': type(error).__name__,
                'message': str(error), 'traceback': ''.join(traceback.format_exception(
                    type(error), error, error.__traceback__))})
            write(_OUTPUT / 'failure-public.json', public)
        except Exception:
            # Disk/permission failures must not replace the original safe report.
            public['failure_persistence_failed'] = True
    print(json.dumps(public), flush=True)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def require(value, code):
    if not value:
        raise ValueError(code)


def exact_complete_and_free_gpus():
    status = read(STUDY / 'status.json')
    audit = read(STUDY / 'delivery/independent-final-audit-001/independent-audit.json')
    require(status.get('stage') == 'completed' and audit.get('passed') is True,
            'prior_complete_study_and_independent_audit_required')
    require(status['final_report_sha256'] == sha(STUDY / 'final_report.json')
            == audit['controller_report_sha256'], 'prior_final_report_identity_changed')
    require(read(STUDY / 'release.json')['id'] == RELEASE, 'executed_release_changed')
    text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,name',
        '--format=csv,noheader,nounits'], text=True, timeout=15)
    rows = list(csv.reader(text.splitlines()))
    require({int(row[0]) for row in rows} == {0, 1, 2, 3}, 'exactly_four_A100_devices_required')
    require(all('A100' in row[2] for row in rows), 'all_four_devices_must_be_A100')
    require(all(int(row[1]) >= 30 * 1024 for row in rows), 'hold_GPU_memory_occupied')
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name',
        '--format=csv,noheader'], text=True, timeout=15)
    require(not apps.strip(), 'hold_unrelated_GPU_compute_active')
    return {'completed_training': 3, 'completed_inference_populations': 8,
            'independent_audit_passed': True, 'all_four_GPUs_free_before_launch': True,
            'owned_visible_GPU': 0, 'prior_final_report_sha256': status['final_report_sha256']}


def fixed_prompts(path):
    expected_blob = 'b9a03ca03b7e94a93b6fc8173e5b20a9638dbfc1'
    raw = path.read_bytes()
    blob = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
    require(blob == expected_blob, 'pinned_official_prompt_constants_changed')
    names = {'BR_PROMPT_TEMPLATE', 'REC_PROMPT_TEMPLATE', 'CRR_PROMPT_TEMPLATE'}
    values = {}
    for node in ast.parse(raw).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    values[target.id] = ast.literal_eval(node.value)
    require(values.keys() == names, 'required_prompt_templates_missing')
    return [
        ('mc', values['BR_PROMPT_TEMPLATE'].format('Which kind of content is visible?',
            'A. A person or object; B. A text-only screen; C. An empty view;'), 'short'),
        ('number', values['REC_PROMPT_TEMPLATE'].format('How many times does a person raise a hand?'), 'short'),
        ('yesno', values['CRR_PROMPT_TEMPLATE'].format('Is the location of a visible object identifiable?'), 'short'),
        ('free64', 'Describe the visible people, objects and motion in the video.', 'free'),
    ]


def tensor_digest(value, torch):
    cpu = value.detach().cpu().contiguous()
    h = hashlib.sha256(str((str(cpu.dtype), list(cpu.shape))).encode())
    h.update(cpu.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def compare_prepared(runtime, direct_steps, direct_record, wrapped):
    torch = runtime.torch
    cached_steps, cached_record, _cache = wrapped
    require(len(cached_steps) == len(direct_steps), 'cached_block_count_differs')
    require(cached_record['native_layout'].question == direct_record['native_layout'].question,
            'wrapper_prompt_changed')
    dlayout, clayout = direct_record['native_layout'], cached_record['native_layout']
    expected = {key: value for key, value in dlayout.inputs.items() if key != 'pixel_values_videos'}
    require(expected.keys() == clayout.inputs.keys()
            and all(torch.equal(value.cpu(), clayout.inputs[key].cpu()) for key, value in expected.items()),
            'native_input_ids_or_positions_metadata_changed')
    require(dlayout.audit == clayout.audit and dlayout.frame_times == clayout.frame_times,
            'source_frame_or_native_prompt_audit_changed')
    for left, right in zip(direct_steps, cached_steps, strict=True):
        require(left.grid == right.grid and left.frame_times == right.frame_times
                and torch.equal(left.tokens.cpu(), right.tokens.cpu()), 'frozen_visual_features_changed')
    with torch.no_grad():
        d = runtime.net.prefix(direct_steps, direct_record)
        c = runtime.net.prefix(cached_steps, cached_record)
    require(torch.equal(d[0], c[0]) and torch.equal(d[1], c[1]), 'native_prefix_or_MRoPE_changed')
    return {'native_inputs_exact': True, 'actual_PTS_and_indices_exact': True,
            'frozen_visual_features_exact': True, 'prefix_embeddings_exact': True, 'MRoPE_exact': True,
            'prefix_tokens': int(d[0].shape[1]), 'prefix_sha256': tensor_digest(d[0], torch),
            'MRoPE_sha256': tensor_digest(d[1], torch)}


def direct_sample(runtime, request):
    # Independently reconstruct the input without either thin runtime entry point.
    from native_runner import free_text_record, load_qualified_clip, sampling_plan, validate_frame_audit
    clip, metadata = load_qualified_clip(request.qualified_clip, runtime.config.media_producer_sha256)
    plan = sampling_plan(clip, metadata)
    record = free_text_record(request, clip, plan)
    images, times, resolved, frame_audit = runtime.modules['core_vlm.data'].decode_observation(
        record, steps=plan['steps'], pixels=65536,
        media=(Path(clip.path), metadata, clip.clip_sha256))
    validate_frame_audit(frame_audit, clip, plan)
    native = runtime.modules['core_vlm.native']
    runtime.bb.visual.eval()
    layout = native.prepare_native(runtime.bb.processor, images, times, resolved, frame_audit,
        allow_native_timestamp_approximation=True)
    steps = native.encode_native(runtime.bb, layout)
    return steps, {**resolved, 'native_layout': layout}


def direct_generate(runtime, steps, record, budget):
    kwargs = {'return_context_audit': True} if runtime.mode != 'none' else {}
    with runtime.torch.no_grad():
        result, first = runtime.net.generate_native(steps, record, max_new_tokens=budget,
            eos_ids=runtime.bb.tokenizer.eos_token_id, return_first_logits=True, **kwargs)
    return result, first.detach().cpu().float()


def run_subject(subject, descriptor, output, runner_dir, producer_sha, prompts):
    require(subject == 'none', 'v3_admits_baseline_none_only')
    stage('subject-start', subject)
    from native_runner import NativeRunner, PublicRequest, RunnerConfig
    from executed_runtime import ExecutedRuntime

    class ObservedRuntime(ExecutedRuntime):
        def sample(self, *args):
            result = super().sample(*args)
            self.last_sample = result
            return result

        def generate_native(self, *args):
            # Cache verification also calls logits; observe only the actual
            # generation entry, not the entire NativeRunner.generate call.
            original = self.bb.logits
            seen = []
            def capture(hidden):
                result = original(hidden)
                if not seen:
                    seen.append(result[0, -1].detach().cpu().float().clone())
                return result
            self.bb.logits = capture
            try:
                result = super().generate_native(*args)
            finally:
                self.bb.logits = original
            require(len(seen) == 1, 'generation_did_not_emit_first_full_vocabulary_logits')
            self.last_first_logits = seen[0]
            return result

    config = RunnerConfig(runtime_source=str(STUDY / 'source'), model=MODEL,
        checkpoint=str(STUDY / 'train' / subject / 'checkpoint-000256'),
        common_full_checkpoint=str(COMMON), subject=subject,
        feature_cache=str(output / 'features' / subject), media_producer_sha256=producer_sha)
    stage('runtime-construction', subject)
    runtime = ObservedRuntime(config)
    stage('runtime-loaded', subject)
    runner = NativeRunner(config, runtime)
    torch = runtime.torch
    original_cache = runtime.bb.new_cache
    cache_events, previous = [], [None]
    def fresh_cache():
        value = original_cache()
        require(value is not previous[0], 'native_factory_reused_previous_cache_object')
        require(int(value.get_seq_length()) == 0, 'native_factory_created_nonempty_cache')
        # Keep one prior cache solely to prevent allocator-ID reuse; it is
        # never passed to any later model call. At most two coexist briefly.
        previous[0] = value
        cache_events.append({'fresh': True, 'initial_sequence_length': 0})
        return value
    runtime.bb.new_cache = fresh_cache
    private, cases = [], []
    first_request, first_generation = None, None
    try:
        for name, prompt, role in prompts:
            request = PublicRequest('engineering-' + name, prompt, str(descriptor), role)
            budget = config.short_max_new_tokens if role == 'short' else config.free_max_new_tokens
            stage('direct-prepare', subject, name)
            direct_steps, direct_record = direct_sample(runtime, request)
            before = len(cache_events)
            stage('direct-generation', subject, name)
            direct, first = direct_generate(runtime, direct_steps, direct_record, budget)
            require(len(cache_events) == before + 1, 'direct_factory_cache_count_changed')
            before = len(cache_events)
            stage('wrapper-cold', subject, name)
            cold = runner.generate(request)
            require(len(cache_events) == before + 1, 'wrapper_factory_cache_count_changed')
            stage('prefix-parity', subject, name)
            prefix_proof = compare_prepared(runtime, direct_steps, direct_record, runtime.last_sample)
            require(cold['feature_cache']['hit'] == 0 and cold['feature_cache']['write'] == 1,
                    'new_subject_cache_was_not_cold')
            require(all(cold['generation'][key] == direct[key] for key in CORE_FIELDS), 'cold_raw_generation_differs')
            require(torch.equal(first, runtime.last_first_logits), 'cold_first_full_vocab_logits_differ')
            cold_first = tensor_digest(runtime.last_first_logits, torch)
            before = len(cache_events)
            stage('wrapper-warm', subject, name)
            warm = runner.generate(request)
            require(len(cache_events) == before + 1, 'warm_factory_cache_count_changed')
            stage('warm-parity', subject, name)
            require(warm['feature_cache']['hit'] == 1 and warm['feature_cache']['write'] == 0,
                    'second_subject_read_was_not_warm')
            require(all(warm['generation'][key] == direct[key] for key in CORE_FIELDS), 'warm_raw_generation_differs')
            require(torch.equal(first, runtime.last_first_logits), 'warm_first_full_vocab_logits_differ')
            compare_prepared(runtime, direct_steps, direct_record, runtime.last_sample)
            require(cold['architecture']['calibration_context'] == warm['architecture']['calibration_context'],
                    'cold_warm_calibration_context_changed')
            private.append({'case': name, 'direct_generation': direct, 'cold': cold, 'warm': warm})
            cases.append({'case': name, 'role': role, 'max_new_tokens': budget,
                'generated_tokens': len(direct['token_ids']), 'raw_tokens_text_EOS_exact': True,
                'first_full_vocab_logits_exact': True, 'first_logits_max_abs_gap': 0.,
                'first_logits_sha256': cold_first, 'cold_write_then_warm_hit': True,
                'prefix_and_observation': prefix_proof, 'quality_scored': False})
            if first_request is None:
                first_request, first_generation = request, {key: direct[key] for key in CORE_FIELDS}
        before = len(cache_events)
        stage('repeat-isolation', subject)
        repeated = runner.generate(first_request)
        require(len(cache_events) == before + 1 and all(repeated['generation'][key] == first_generation[key]
                for key in CORE_FIELDS), 'A_B_A_cross_request_isolation_failed')
        # A separate namespace must be cold then physically warm for this
        # baseline. Cross-subject reuse is not admitted by a one-subject gate.
        stage('shared-cache', subject)
        neutral = NativeRunner(replace(config, feature_cache=str(output / 'features/shared')), runtime)
        neutral_result = neutral.generate(first_request)
        require(neutral_result['feature_cache']['hit'] == 0
                and neutral_result['feature_cache']['write'] == 1,
                'neutral_frozen_cache_was_not_cold')
        neutral_warm = neutral.generate(first_request)
        require(neutral_warm['feature_cache']['hit'] == 1
                and neutral_warm['feature_cache']['write'] == 0
                and all(neutral_warm['generation'][key] == first_generation[key] for key in CORE_FIELDS),
                'neutral_frozen_cache_warm_reuse_failed')
        require(len(cache_events) == 15, 'baseline_fresh_cache_total_changed')
        write(output / (subject + '-PRIVATE-generation.json'), private)
        stage('subject-complete', subject)
        return {'subject': subject, 'passed': True, 'cases': cases,
                'fresh_cache_constructor_events': len(cache_events), 'A_B_A_isolation_exact': True,
                'separate_namespace_cold_then_warm_vision_cache': True,
                'cross_subject_cache_reuse_admitted': False,
                'actual_checkpoint_copy_exact': runtime.proof['exact_loaded_parameters'],
                'GPU_used': 0, 'quality_scored': False}
    finally:
        runtime.bb.new_cache = original_cache
        previous[0] = None
        runtime.close()
        del runner, runtime
        gc.collect()
        torch.cuda.empty_cache()


def main():
    global _OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--runner-dir', type=Path,
        default=Path('/data/yyy/tracevl-official-runner-admission-v3-20261201-001/thinrunner-v2'))
    parser.add_argument('--ovo-constants', type=Path,
        default=Path('/data/yyy/tracevl-official-protocol-prep-20261201-001/source/ovo/upstream/constant.py'))
    args = parser.parse_args()
    stage('preflight')
    wrapper_pins = read(Path(__file__).with_name('runner-source-pins.json'))['files']
    require(all(sha(args.runner_dir / name) == expected for name, expected in wrapper_pins.items()),
            'versioned_thinrunner_wrapper_source_changed')
    started = time.monotonic()
    def wall_budget(_signal, _frame):
        raise TimeoutError('engineering_admission_wall_budget_exceeded')
    signal.signal(signal.SIGALRM, wall_budget)
    signal.alarm(1800)
    require(os.environ.get('USE_HUB_KERNELS') == 'NO', 'preimport_Torch_environment_required')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'only_physical_GPU0_may_be_used')
    gate = exact_complete_and_free_gpus()
    args.out.mkdir(parents=True, exist_ok=False)
    _OUTPUT = args.out
    stage('output-created')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.runner_dir.resolve()))
    from producer import build_fixture
    from native_runner import file_sha
    stage('fixture-build')
    fixture = build_fixture(STUDY / 'train.jsonl', args.out / 'fixture')
    stage('fixture-qualified')
    producer_sha = file_sha(Path(__file__).with_name('producer.py'))
    stage('prompt-bind')
    prompts = fixed_prompts(args.ovo_constants)
    # Clip production is CPU-only. Re-check all four devices immediately before
    # loading the first model, because another job could have started meanwhile.
    stage('gpu-preimport-gate')
    require(exact_complete_and_free_gpus() == gate, 'pre_GPU_gate_changed')
    results = []
    for subject in ('none',):
        results.append(run_subject(subject, Path(fixture['descriptor']), args.out, args.runner_dir,
            producer_sha, prompts))
        # Function-frame references are now gone, so collect bound-method/model
        # cycles before loading the next checkpoint. No model is kept live.
        gc.collect()
        sys.modules['torch'].cuda.empty_cache()
    require(all(item['passed'] for item in results), 'one_subject_admission_failed')
    receipt = {'complete': True, 'passed': True, 'engineering_only': True,
        'scope': 'Baseline none-only TRAIN-clip adapter/native-factory parity, not benchmark quality or complete official protocol admission',
        'gate': gate, 'fixture': fixture['publicproof'], 'subjects': results,
        'source_sha256': {name: sha(Path(__file__).with_name(name)) for name in ('admit.py', 'producer.py')},
        'thinrunner_v2_source_sha256': wrapper_pins,
        'wall_seconds': time.monotonic() - started, 'raw_training_paths_or_ids_exported': False,
        'model_training_performed': False, 'benchmark_quality_scored': False,
        'official_ready': False, 'short_prefix_under4_interface_added': False,
        'limits': ['One qualified TRAIN clip; synthetic prompts; no benchmark labels or quality read.',
                   'Cache verification recomputes vision; timings are not production throughput.',
                   'No full benchmark clips, frame-budget comparison, short-prefix model path or audio admission.']}
    stage('receipt-write')
    write(args.out / 'receipt.json', receipt)
    stage('complete')
    signal.alarm(0)
    print(json.dumps({'complete': True, 'passed': True, 'receipt_sha256': sha(args.out / 'receipt.json'),
                      'engineering_only': True, 'official_ready': False}), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        persist_failure(error)
        raise SystemExit(2)
