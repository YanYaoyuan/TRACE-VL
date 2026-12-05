"""Independent stdlib metadata/raw-score audit; execute only on A100 CPU.
No model import, inference, media decode, or modification of frozen evidence.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import statistics
import sys
sys.dont_write_bytecode = True

ROOT = Path('/data/yyy/tracevl-runs/official-history-triad-20261204-001')
SOURCE = Path('/data/yyy/tracevl-official-history-triad-20261204-001/benchmarks/official_history_triad_20261204')
OLD = Path('/data/yyy/tracevl-runs/official-full-evaluation-20261203-001')
GG = Path('/data/yyy/tracevl-runs/official-grid-read-control-20261204-001')
REPORT_SHA = 'bfaa93191124fa9059c6c39d5ba3e38c00b1f2d3a8c9256f2ccdf5fe32b2a655'
COMPLETE_SHA = 'c3c5b9e0455e0f194387a60d53979902e38fbcabf8054a9cc4007763650f6783'
SOURCE_SHA = 'e380d07a36a4db0ef2044ddbfadc800b12c8c343e48624dad68e46548dab5d02'
BASELINE_SHA = '5d4e83bc1c381e81386d7d0099f29b789dab174232b1dd390b3cf32b4fa93923'
TABLE_SHA = '36eaaee2accb2cae7dcad17ae12f18838182458f5cb1932e24eaedf823cb810a'
ANNOTATION = Path('/nas-data/vlm/data/OVO_Bench/ovo_bench_new.json')
ANNOTATION_SHA = 'dc4a90daf26764dc8ab8b228ea4af864ba2ea50c2833ead8c9af6573f78ccf97'
CENSUS = Path('/data/yyy/tracevl-runs/official-ovo-source-qualification-20261201-001/private/snapshots')
CENSUS_SHA = '9df94ece5479088f63ab4ffba5bc379bf13f39e0706b2cf64d22835e67bb7958'
CATEGORIES = {'backward': ('EPM', 'ASI', 'HLD'), 'realtime': ('OCR', 'ACR', 'ATR', 'STU', 'FPD', 'OJR'), 'forward': ('REC', 'SSR', 'CRR')}
TASKS = tuple(task for tasks in CATEGORIES.values() for task in tasks)
LABELS = ('full', 'compressed', 'recent')
PAIRS = (('full', 'compressed'), ('full', 'recent'), ('compressed', 'recent'))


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


def bound(path, expected):
    need(sha(path) == expected, 'pinned_artifact_changed')
    return read(path)


def score(task, response, gold):
    if response is None:
        return 0
    need(isinstance(response, str), 'nonraw_response')
    if task not in CATEGORIES['forward']:
        return int(gold in response)
    if task == 'REC':
        return int(''.join(re.findall(r'\d+', response)) == str(gold))
    return int((response == 'N' and gold == 0) or (response == 'Y' and gold == 1) or ('No' if gold == 0 else 'Yes') in response)


def generation(value):
    fields = {'token_ids', 'response', 'eos', 'truncated', 'stop_reason', 'stop_token_id', 'predicted_tokens', 'max_new_tokens'}
    need(set(value) == fields and isinstance(value['response'], str) and value['max_new_tokens'] == 8
         and isinstance(value['token_ids'], list) and all(type(token) is int and token >= 0 for token in value['token_ids'])
         and type(value['eos']) is bool and type(value['truncated']) is bool and value['eos'] != value['truncated']
         and value['predicted_tokens'] == len(value['token_ids']) + int(value['eos']) and 1 <= value['predicted_tokens'] <= 8,
         'raw_generation_tokens_or_EOS_invalid')
    need((value['eos'] and value['stop_reason'] == 'eos' and type(value['stop_token_id']) is int)
         or (not value['eos'] and value['stop_reason'] == 'max_new_tokens' and value['stop_token_id'] is None
             and len(value['token_ids']) == 8), 'raw_stop_metadata_invalid')


def temporal(row, poll):
    names = ('ask_time', 'clue_time', 'start_time', 'end_time', 'start_times', 'end_times', 'all_steps', 'tutorial')
    return {name: row[name] for name in names if name in row}, None if poll is None else row['test_info'][poll]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'audit-20261205.json')
    args = parser.parse_args()
    completion = bound(ROOT / 'export/completion.json', COMPLETE_SHA)
    report = bound(ROOT / 'final-report.json', REPORT_SHA)
    source = bound(SOURCE / 'source-manifest.json', SOURCE_SHA)
    for name, expected in source['files'].items():
        need(Path(name).name == name and sha(SOURCE / name) == expected, 'frozen_source_changed')
    need(completion.get('complete') is True and completion.get('passed') is True and completion.get('package_sha256') == SOURCE_SHA
         and completion.get('final_report_sha256') == REPORT_SHA and completion.get('old9105_and_GG3035_unchanged') is True,
         'complete_source_bound_triad_required')
    protocol = read(SOURCE / 'protocol.json')
    need(sha(SOURCE / 'protocol.json') == completion['protocol_sha256'] == report['protocol_sha256'], 'protocol_binding_changed')
    checkpoint = bound(Path(protocol['grid_checkpoint']) / 'complete.json', protocol['grid_complete_sha256'])
    need(checkpoint['update'] == 256 and checkpoint['adapter_sha256'] == protocol['grid_parameter_sha256'], 'grid256_checkpoint_misbinding')
    for name, expected in checkpoint['files'].items():
        need(not Path(name).is_absolute() and '..' not in Path(name).parts and sha(Path(protocol['grid_checkpoint']) / name) == expected, 'grid256_checkpoint_file_changed')
    baseline = bound(ROOT / 'private/baseline-hashes.json', BASELINE_SHA)
    need(report['baseline_snapshot_sha256'] == completion['baseline_snapshot_sha256'] == BASELINE_SHA, 'baseline_binding_changed')
    old = baseline['old9105']
    for path, key in ((OLD / 'export/pipeline-completion.json', 'old_completion_sha256'), (OLD / 'complete-score.json', 'old_score_sha256'),
            (Path('/data/yyy/tracevl-runs/official-decode-deadline-20261204-001/final-audit-20261204.json'), 'old_final_audit_sha256')):
        bound(path, old[key])
    manifest = bound(OLD / 'input-composition/inputs.private.json', old['input_manifest_sha256'])
    entries = manifest['descriptors']; ids = [entry['decision_id'] for entry in entries]
    need(manifest['complete'] is True and manifest['id'] == digest({key: value for key, value in manifest.items() if key != 'id'})
         and len(ids) == len(set(ids)) == 3035, 'full3035_inputs_required')
    names = {hashlib.sha256(key.encode()).hexdigest() + '.json' for key in ids}
    for folder, snapshot in [(OLD / arm, old['subjects'][arm]) for arm in ('full_full', 'grid_full', 'original4b_full')] + [(GG / 'grid_grid', baseline['GG'])]:
        run = bound(folder / 'run.json', snapshot['run_sha256'])
        need(run['id'] == digest({key: value for key, value in run.items() if key != 'id'}) and run['ids'] == ids
             and set(snapshot['units']) == names and {path.name for path in (folder / 'questions').glob('*.json')} == names,
             'preserved_baseline_population_changed')
        for name, expected in snapshot['units'].items():
            need(sha(folder / 'questions' / name) == expected, 'preserved_baseline_raw_changed')
    bound(GG / 'export/completion.json', baseline['GG']['completion_sha256']); bound(GG / 'final-report.json', baseline['GG']['final_report_sha256'])
    annotation = bound(ANNOTATION, ANNOTATION_SHA)
    expanded = []
    hld_texts = Counter(row['options'][row['gt']] for row in annotation if row['task'] == 'HLD')
    for index, row in enumerate(annotation):
        task = row['task']; polls = enumerate(row['test_info']) if task in CATEGORIES['forward'] else [(None, row)]
        for poll, item in polls:
            gold = item['count'] if task == 'REC' else item['type'] if task in ('SSR', 'CRR') else chr(65 + row['gt'])
            expanded.append((digest([index, str(row['id']), task, poll]), index, poll, task, row['video'], gold, float(item['realtime'])))
    need(len(annotation) == 1640 and [row[0] for row in expanded] == ids, 'independent_expanded3035_population_differs')
    census = [path for path in CENSUS.glob('*/sources.private.json') if sha(path) == CENSUS_SHA]
    need(len(census) == 1, 'unique_bound_source_census_required')
    source_rows = read(census[0])['sources']; clusters = {row['source']: row['source_sha256'] for row in source_rows}
    need(len(source_rows) == len(clusters) == 644 and len(set(clusters.values())) == 642
         and set(clusters) == {row[4] for row in expanded}, 'all644_records642_byteclusters_required')
    table = bound(ROOT / 'private/per-question-evidence-table.json', TABLE_SHA)
    need(table['complete'] is True and table['decisions'] == len(table['rows']) == 3035
         and [row['decision_id'] for row in table['rows']] == ids and report['per_question_private_table']['sha256'] == TABLE_SHA, 'complete_bound_private_table_required')
    folders = {'full': ROOT / 'grid_full_timed', 'compressed': GG / 'grid_grid', 'recent': ROOT / 'grid_recent'}
    runs = {label: read(folder / 'run.json') for label, folder in folders.items()}
    for label, run in runs.items():
        need(run['id'] == digest({key: value for key, value in run.items() if key != 'id'}) and run['ids'] == ids
             and run['input_manifest_sha256'] == old['input_manifest_sha256']
             and {path.name for path in (folders[label] / 'questions').glob('*.json')} == names, 'raw_run_binding_or_coverage_differs')
        if label != 'compressed':
            need(run['package_sha256'] == SOURCE_SHA and run['protocol_sha256'] == report['protocol_sha256']
                 and run['baseline_snapshot_sha256'] == BASELINE_SHA, 'new_raw_run_source_misbinding')
    model_config = Path('/data/yyy/tracevl-data/core-pool-probe-2efc7cc/model/config.json')
    vision = read(model_config)['vision_config']; unit = vision['patch_size'] * vision['spatial_merge_size']
    totals = {label: {task: [0, 0] for task in TASKS} for label in LABELS}; values = {label: [] for label in LABELS}; paired = []
    flips = {left + '_minus_' + right: Counter() for left, right in PAIRS}
    hld_flips = {name: Counter() for name in flips}
    for decision, entry, table_row in zip(expanded, entries, table['rows']):
        key, index, poll, task, video, gold, time = decision; filename = hashlib.sha256(key.encode()).hexdigest() + '.json'
        descriptor = bound(entry['path'], entry['sha256']); prior = read(OLD / 'grid_full/questions' / filename)
        need(descriptor['decision_id'] == key and descriptor['purpose'] == 'benchmark', 'descriptor_decision_mismatch')
        observation, clocks = prior['observation'], prior['encoded_clocks']; pairs = observation['frame_times']; blocks = len(pairs)
        h, w = observation['frame_hw']; dense = (h // unit) * (w // unit)
        need(h % unit == w % unit == 0 and 2 <= blocks <= 64 and len(observation['frame_indices']) == blocks * 2
             and clocks['annotation_time'] == time and clocks['requested_ceil_seconds'] == math.ceil(time), 'actual_observation_clock_geometry_invalid')
        correctness, seconds = {}, {}
        for label in LABELS:
            value = read(folders[label] / 'questions' / filename); arch = value['architecture']; generated = value['generation']; generation(generated)
            need(value['run'] == runs[label]['id'] and value['request_id'] == key and value['raw_response'] == generated['response']
                 and value['descriptor_sha256'] == entry['sha256'] and value['observation'] == observation and value['encoded_clocks'] == clocks
                 and value['feature_cache']['hit'] == 1 and value['feature_cache']['write'] == 0
                 and value['checkpoint_runtime']['checkpoint']['adapter_sha256'] == protocol['grid_parameter_sha256']
                 and value['checkpoint_runtime']['checkpoint_complete_sha256'] == protocol['grid_complete_sha256']
                 and value['checkpoint_runtime']['model_base']['config.json'] == sha(model_config), 'raw_weights_inputs_cache_or_generation_binding_invalid')
            selected = list(range(blocks)) if label != 'recent' else [blocks - 2, blocks - 1]
            tokens = [dense] * blocks if label == 'full' else [16] * (blocks - 2) + [dense] * 2 if label == 'compressed' else [dense] * 2
            need(arch['visual_tokens_per_step'] == tokens and arch['visual_tokens_total'] == sum(tokens)
                 and arch['observed_frame_count'] == 2 * blocks and arch['prefix_frame_count'] == 2 * len(selected)
                 and arch['native_prefix'] == ('recent' if label == 'recent' else 'all')
                 and arch['mode'] == ('grid' if label == 'compressed' else 'full')
                 and arch['recent_dense_steps'] == (0 if label == 'full' else 2), 'actual_consumed_geometry_differs')
            if label == 'full':
                need(generated == prior['generation'] and value['raw_response'] == prior['raw_response'], 'full_raw_replay_differs')
            consumed = table_row['consumed_readout'][label]
            need(consumed['lm_consumed_block_indices'] == selected and consumed['lm_consumed_frame_times'] == [pairs[i] for i in selected]
                 and consumed['lm_consumed_visual_tokens'] == sum(tokens) and consumed['actual_prefix_tokens'] == arch['prefix_tokens']
                 and consumed['visual_tokens_per_consumed_block'] == tokens and consumed['acquired_sampled_blocks'] == blocks
                 and consumed['acquired_sampled_frames'] == 2 * blocks and consumed['lm_consumed_frame_count'] == 2 * len(selected), 'private_table_consumed_readout_differs')
            timing = value['timing']; seconds[label] = timing['warm_request_end_to_end_seconds']
            need(type(seconds[label]) in (int, float) and math.isfinite(seconds[label]) and seconds[label] >= 0
                 and timing['includes_clip_hash_metadata_feature_load_prefix_and_LM_generation'] is True
                 and timing['excludes_model_initialization_and_queue_wait'] is True, 'invalid_warm_timing_scope')
            correctness[label] = score(task, value['raw_response'], gold); totals[label][task][0] += correctness[label]; totals[label][task][1] += 1
            need(table_row['raw_responses'][label] == value['raw_response'] and table_row['generation_stop_metadata'][label] == generated, 'private_table_raw_generation_differs')
            values[label].append(value)
        fields, native_poll = temporal(annotation[index], poll); meta = table_row['native_annotation_temporal_metadata']
        need(table_row['correct'] == correctness and table_row['warm_request_end_to_end_seconds'] == seconds
             and table_row['gold_private_review_only'] == gold and table_row['task'] == task and table_row['video'] == video
             and table_row['parent_index'] == meta['parent_index'] == index and table_row['poll_index'] == meta['poll_index'] == poll
             and table_row['source_byte_sha256'] == clusters[video] and table_row['acquired_observation'] == observation
             and table_row['encoded_clocks'] == clocks and meta['native_parent_temporal_fields'] == fields and meta['native_poll_metadata'] == native_poll
             and meta['supporting_evidence_intervals'] is None and meta['annotation_sha256'] == ANNOTATION_SHA, 'private_table_correctness_timing_or_metadata_differs')
        for left, right in PAIRS:
            difference = correctness[left] - correctness[right]; pattern = 'wins' if difference > 0 else 'losses' if difference < 0 else 'ties'
            flips[left + '_minus_' + right][pattern] += 1
            if task == 'HLD':
                hld_flips[left + '_minus_' + right][pattern] += 1
        paired.append({'cluster': clusters[video], 'task': task, 'correct': correctness, 'seconds': seconds})
    # The sole reused computation is authenticated frozen paired-bootstrap math;
    # annotation expansion, raw scoring, identities and geometry above are independent.
    spec = importlib.util.spec_from_file_location('audited_frozen_triad_math', SOURCE / 'score_complete.py')
    math_module = importlib.util.module_from_spec(spec); spec.loader.exec_module(math_module)
    for label in LABELS:
        per_task = {task: {'decisions': n, 'correct': correct, 'percent': 100 * correct / n} for task, (correct, n) in totals[label].items()}
        macros = {category: sum(per_task[task]['percent'] for task in tasks) / len(tasks) for category, tasks in CATEGORIES.items()}
        need(report['scores'][label]['per_task'] == per_task and report['scores'][label]['category_task_macro_percent'] == macros
             and report['scores'][label]['official_formula_overall_percent'] == sum(macros.values()) / 3, 'independent_raw_score_macro_differs')
        costs = report['actual_tokens_frames_and_same_scope_warm_timing'][label]
        for field in ('prefix_tokens', 'visual_tokens_total', 'observed_frame_count', 'prefix_frame_count'):
            samples = [value['architecture'][field] for value in values[label]]
            need(all(type(item) is int and item > 0 for item in samples) and costs[field] == {'min': min(samples), 'mean': statistics.mean(samples), 'max': max(samples)}, 'independent_actual_token_cost_differs')
        times = sorted(value['timing']['warm_request_end_to_end_seconds'] for value in values[label])
        quantile = lambda p: times[int((len(times) - 1) * p)] * (1 - ((len(times) - 1) * p) % 1) + times[math.ceil((len(times) - 1) * p)] * (((len(times) - 1) * p) % 1)
        numerical = {'requests': 3035, 'hits': 3035, 'writes': 0, 'mean_seconds': statistics.mean(times), 'p50_seconds': quantile(.5), 'p95_seconds': quantile(.95), 'sum_worker_request_seconds': sum(value['timing']['warm_request_end_to_end_seconds'] for value in values[label])}
        need(all(costs['warm_request_timing'][key] == number if type(number) is int else math.isclose(costs['warm_request_timing'][key], number, rel_tol=1e-12, abs_tol=1e-12) for key, number in numerical.items()), 'independent_warm_latency_cost_differs')
    replay = math_module.paired_triad(paired, replicates=4000, seed=23, margin=2.)
    need(replay == report['paired_statistics'], 'source_bound4000_seed23_paired_intervals_differ')
    need(all(dict(counts) == replay['paired_comparisons'][name]['question_weighted_discordance_counts_not_macro_effect'] for name, counts in flips.items()), 'independent_flip_counts_differ')
    result = {'complete': True, 'passed': True, 'audit_source_sha256': sha(__file__), 'report_sha256': REPORT_SHA, 'completion_sha256': COMPLETE_SHA,
        'frozen_package_sha256': SOURCE_SHA, 'baseline_snapshot_sha256': BASELINE_SHA, 'private_table_sha256': TABLE_SHA,
        'original_parents': 1640, 'decisions_per_arm': 3035, 'raw_predictions_checked': 9105, 'preserved_baseline_predictions_hashed': 12140,
        'sources': 644, 'exact_source_byte_clusters': 642, 'independent_ID_gold_score_macro_and_flip_recomputation': True,
        'full_saved_GF_generation_exact': True, 'private_table3035_matches_raw_and_annotations': True,
        'actual_tokens_and_frames_checked': True, 'independent_raw_cost_agrees': True, 'cost_float_abs_rel_tolerance': 1e-12, 'source_bound_paired4000_seed23_replay_exact': True,
        'model_import_inference_or_media_decode_performed': False, 'media_binaries_rehashed': False,
        'official_macro_percent': {label: report['scores'][label]['official_formula_overall_percent'] for label in LABELS},
        'per_task_correct_and_decisions': totals,
        'HLD_native_gold_option_census': {'decisions': sum(hld_texts.values()), 'distinct_exact_gold_option_texts': len(hld_texts),
            'unable_to_answer_normalized_count': sum(count for text, count in hld_texts.items() if text.strip().casefold() == 'unable to answer'),
            'all_native_HLD_gold_options_are_unanswerable': all(text.strip().casefold() == 'unable to answer' for text in hld_texts),
            'exact_option_text_sha256_counts': {hashlib.sha256(text.encode()).hexdigest(): count for text, count in hld_texts.items()},
            'raw_option_text_or_question_IDs_published': False, 'per_pair_correctness_flips': {key: dict(value) for key, value in hld_flips.items()},
            'interpretation': 'If all native gold options are unable-to-answer, HLD gains are correct abstention behavior; they do not demonstrate retrieval of older localized detail. Official scores are unchanged.'}}
    raw = json.dumps(result, indent=2, allow_nan=False) + '\n'; args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        need(args.out.read_text() == raw, 'immutable_existing_audit_differs')
    else:
        with args.out.open('x') as handle:
            handle.write(raw)
    print(json.dumps({'complete': True, 'passed': True, 'decisions_per_arm': 3035, 'audit_sha256': sha(args.out)}))


if __name__ == '__main__':
    main()
