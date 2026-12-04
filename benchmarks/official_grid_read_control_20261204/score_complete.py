"""Complete-only GG score and paired GF-GG/FF-GG exact-source bootstrap."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import random
import statistics

from controller import (AUDIT_SHA, MANIFEST_SHA, OLD_OUT, SCORE_SHA, need, read, sha,
                        validate_admission, validate_old_snapshot, write)
from grid_common import authenticate, frozen_modules
from run_benchmark import inputs, population, validate_run

SOURCE_SNAPSHOT_SHA = '9df94ece5479088f63ab4ffba5bc379bf13f39e0706b2cf64d22835e67bb7958'
CENSUS = Path('/data/yyy/tracevl-runs/official-ovo-source-qualification-20261201-001')
CATEGORIES = {'backward': ('EPM', 'ASI', 'HLD'), 'realtime': ('OCR', 'ACR', 'ATR', 'STU', 'FPD', 'OJR'),
              'forward': ('REC', 'SSR', 'CRR')}
TASKS = tuple(task for tasks in CATEGORIES.values() for task in tasks)


def percentile(values, p):
    values = sorted(values)
    index = (len(values) - 1) * p
    lower, fraction = int(index), index - int(index)
    return values[lower] if fraction == 0 else values[lower] * (1 - fraction) + values[lower + 1] * fraction


def official_macro(totals):
    need(set(totals) == set(TASKS) and all(totals[task][1] > 0 for task in TASKS), 'all_fixed_OVO_tasks_required')
    result = {category: 100 * statistics.mean(totals[task][0] / totals[task][1] for task in tasks)
              for category, tasks in CATEGORIES.items()}
    result['overall'] = statistics.mean(result[category] for category in CATEGORIES)
    return result


def paired_macro(rows):
    """Rows contain label-scored paired differences, never select a subset."""
    grouped = defaultdict(dict)
    for cluster, task, difference in rows:
        value = grouped[cluster].setdefault(task, [0., 0])
        value[0] += difference
        value[1] += 1
    clusters = [grouped[key] for key in sorted(grouped)]
    def estimate(chosen):
        totals = {task: [0., 0] for task in TASKS}
        for cluster in chosen:
            for task, values in cluster.items():
                totals[task][0] += values[0]
                totals[task][1] += values[1]
        return None if any(totals[task][1] == 0 for task in TASKS) else official_macro(totals)
    point = estimate(clusters)
    need(point is not None, 'all_tasks_in_complete_paired_population_required')
    rng, draws, rejected = random.Random(23), {name: [] for name in (*CATEGORIES, 'overall')}, 0
    while len(draws['overall']) < 4000:
        need(len(draws['overall']) + rejected < 100000, 'bounded_complete_task_bootstrap_exhausted')
        value = estimate([clusters[rng.randrange(len(clusters))] for _ in clusters])
        if value is None:
            rejected += 1
            continue
        for name in draws:
            draws[name].append(value[name])
    return {'replicates': 4000, 'seed': 23, 'exact_source_byte_clusters': len(clusters),
        'rejected_empty_task_resamples': rejected, 'method': 'Paired source-byte clusters; unchanged category/task-macro formula; redraw undefined empty-task replicates',
        'effects': {name: {'delta_pp': point[name], 'source_cluster_95_interval_pp': [percentile(draws[name], p) for p in (.025, .975)]}
                    for name in draws}}


def source_clusters(dataset):
    matches = [path for path in (CENSUS / 'private/snapshots').glob('*/sources.private.json') if sha(path) == SOURCE_SNAPSHOT_SHA]
    need(len(matches) == 1, 'same_all644_source_snapshot_required')
    source_rows = read(matches[0])['sources']
    sources = {row['source']: row['source_sha256'] for row in source_rows}
    need(len(source_rows) == len(sources) == 644
         and set(sources) == {decision.video for decision in dataset.decisions}
         and len(set(sources.values())) == 642, 'all644_sources_must_collapse_to642_exact_byte_clusters')
    return sources


def cost_summary(values):
    return {key: {'min': min(value['architecture'][key] for value in values),
                 'mean': statistics.mean(value['architecture'][key] for value in values),
                 'max': max(value['architecture'][key] for value in values)}
            for key in ('prefix_tokens', 'visual_tokens_total')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('protocol', 'root', 'out'):
        parser.add_argument('--' + key, required=True, type=Path)
    args = parser.parse_args()
    _protocol, package_sha = authenticate(args.protocol)
    baseline = read(args.root / 'private/old9105-hash-baseline.json')
    validate_old_snapshot(baseline)
    if args.out.exists():
        previous = read(args.out)
        need(previous.get('complete') is True and previous.get('package_sha256') == package_sha
             and previous.get('protocol_sha256') == sha(args.protocol), 'existing_supplement_report_identity_changed')
        return
    adapter, dataset = population()
    descriptors = inputs(dataset)
    ids = [decision.decision_id for decision in dataset.decisions]
    folder = args.root / 'grid_grid'
    run = read(folder / 'run.json')
    admission_path = args.root / 'TRAIN-admission/admission-receipt.json'
    validate_admission(read(admission_path), package_sha, sha(args.protocol))
    validate_run(run, package_sha, sha(args.protocol), sha(admission_path), ids)
    expected = {hashlib.sha256(key.encode()).hexdigest() + '.json' for key in ids}
    need({path.name for path in (folder / 'questions').glob('*.json')} == expected,
         'all_GG3035_complete_before_any_new_score_required')
    frozen = frozen_modules()
    sources = source_clusters(dataset)
    predictions = {name: [] for name in ('grid_grid', 'grid_full', 'full_full')}
    units = {name: [] for name in predictions}
    scored = {name: {} for name in predictions}
    for decision in dataset.decisions:
        key = decision.decision_id
        filename = hashlib.sha256(key.encode()).hexdigest() + '.json'
        same_observation = None
        for name in predictions:
            root = folder if name == 'grid_grid' else OLD_OUT / name
            value = read(root / 'questions' / filename)
            expected_run = run if name == 'grid_grid' else read(root / 'run.json')
            need(value.get('run') == expected_run['id'] and value.get('request_id') == key
                 and value.get('descriptor_sha256') == descriptors[key]['sha256']
                 and value.get('raw_response') == value['generation']['response'], 'complete_raw_prediction_binding_differs')
            frozen['common'].validate_generation(value['generation'], 8)
            need(value['feature_cache']['hit'] == 1 and value['feature_cache']['write'] == 0
                 if name != 'full_full' else True, 'same_dense_features_must_be_warm_for_GF_and_GG')
            observation = (value['observation'], value['encoded_clocks'])
            need(same_observation is None or observation == same_observation, 'paired_observed_frames_or_encoded_clock_changed')
            same_observation = observation
            if name in ('grid_grid', 'grid_full'):
                need(value['checkpoint_runtime']['checkpoint']['adapter_sha256'] == run['grid_parameter_sha256'],
                     'GF_GG_must_use_identical_grid256_weights')
            predictions[name].append({'decision_id': key, 'response': value['raw_response']})
            units[name].append(value)
            scored[name][key] = adapter.exact_raw_score(decision.task, value['raw_response'], dataset.private_gold[key])
        pooled, full = units['grid_grid'][-1]['architecture'], units['grid_full'][-1]['architecture']
        dense = full['visual_tokens_per_step']
        need(pooled.get('mode') == 'grid' and pooled.get('recent_dense_steps') == 2
             and pooled.get('native_prefix') == 'all'
             and pooled.get('visual_tokens_per_step') == [16] * (len(dense) - 2) + dense[-2:]
             and pooled.get('visual_tokens_total') == sum(pooled['visual_tokens_per_step']),
             'actual_GG_grid4_history_recent2_dense_cost_proof_required')
    scores = {name: adapter.score_complete(dataset, value) for name, value in predictions.items()}
    old_score = read(OLD_OUT / 'complete-score.json')
    need(sha(OLD_OUT / 'complete-score.json') == SCORE_SHA
         and all(scores[name] == old_score['subjects'][name] for name in ('grid_full', 'full_full')),
         'saved_full_read_raw_scorer_must_replay_exactly')
    contrasts = {}
    for left in ('grid_full', 'full_full'):
        rows = [(sources[decision.video], decision.task,
                 scored[left][decision.decision_id] - scored['grid_grid'][decision.decision_id])
                for decision in dataset.decisions]
        contrasts[left + '_minus_grid_grid'] = paired_macro(rows)
    times = [value['timing']['warm_request_end_to_end_seconds'] for value in units['grid_grid']]
    raw_path = folder / 'raw-predictions.private.json'
    write(raw_path, predictions['grid_grid'], immutable=True)
    validate_old_snapshot(baseline)
    result = {'complete': True, 'decisions': 3035, 'sources': 644, 'exact_source_byte_clusters': 642,
        'all_644_original_sources_included': True, 'formerly_held_sources_included': 2,
        'package_sha256': package_sha, 'protocol_sha256': sha(args.protocol), 'input_manifest_sha256': MANIFEST_SHA,
        'old_score_sha256': SCORE_SHA, 'old_final_audit_sha256': AUDIT_SHA,
        'old9105_baseline_sha256': sha(args.root / 'private/old9105-hash-baseline.json'), 'old9105_unchanged': True,
        'scores': scores, 'paired_comparisons': contrasts,
        'primary': 'grid_full minus grid_grid: identical grid256 weights and observed frames, different input detail/token count/compute',
        'secondary': 'full_full minus grid_grid: changes both training and input interface; not an isolated architecture effect',
        'prefix_token_and_visual_cost': {name: cost_summary(value) for name, value in units.items()},
        'GG_warm_cache_timing': {'requests': 3035, 'hits': 3035, 'writes': 0,
            'mean_seconds': statistics.mean(times), 'p50_seconds': percentile(times, .5), 'p95_seconds': percentile(times, .95),
            'sum_worker_request_seconds': sum(times), 'scope': 'Includes clip hashes, metadata, warm feature load, prefix and LM generation; excludes model load/queue; not a paired GF latency speedup measurement'},
        'supplemental_selected_after_prior_full_read_scores_seen': True, 'exploratory_unadjusted': True,
        'replicates': 4000, 'seed': 23, 'new_training': False, 'new_memory_or_architecture_claim': False,
        'automatic_gain_threshold_or_scale_up': False, 'official_submission_claimed': False,
        'global_training_purity_or_common_origin_independence_claimed': False,
        'raw_prediction_ids_or_source_paths_exported': False}
    write(args.out, result, immutable=True)
    print(__import__('json').dumps({'complete': True, 'GG_decisions': 3035, 'report_sha256': sha(args.out)}))


if __name__ == '__main__':
    main()
