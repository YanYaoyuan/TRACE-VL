"""Independent numeric-data replay of released anonymous cluster aggregates.

No project/auditor imports, no model or checkpoint execution, no raw logits.
"""
from pathlib import Path
import hashlib
import json
import math
import numpy as np

import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data', type=Path, required=True, help='Extracted verified anonymous bundle directory')
parser.add_argument('--out', type=Path, required=True, help='Numeric receipt output directory')
args = parser.parse_args()
DATA, OUT = args.data, args.out
OUT.mkdir(parents=True, exist_ok=True)
manifest = json.loads((DATA / 'bundle-manifest.json').read_text())
verified = {}
for name, expected in manifest['files'].items():
    assert not Path(name).is_absolute() and '..' not in Path(name).parts
    actual = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
    assert actual == expected, name
    verified[name] = actual
assert verified['controller-final-report.json'] == manifest['controller_report_sha256']
source = json.loads((DATA / 'anonymous-cluster-sufficient-statistics.json').read_text())
report = json.loads((DATA / 'controller-final-report.json').read_text())
assert source['raw_logits_or_ids'] is False and source['source_labels'] is False
assert source['bootstrap']['seed'] == 23 and source['bootstrap']['samples'] == 4000
assert source['bootstrap']['question_weighted'] is True
errors = []
comparisons = 0
exact_checks = 0
subjects = ('initial_full', 'none', 'unnormalized', 'conserved')
metric_map = {'gold_option_nll': ('gold_option_nll', 1.),
              'strict_correct': ('strict_accuracy', 1.),
              'choice_correct': ('option_accuracy', 1.),
              'format_valid': ('format_valid_fraction', 1.)}
results = {}

def same(actual, expected, name):
    global comparisons
    delta = abs(float(actual) - float(expected))
    assert math.isfinite(delta) and delta < 1e-10, (name, actual, expected)
    errors.append(delta)
    comparisons += 1

for dataset, payload in source['datasets'].items():
    clusters = payload['cluster_sufficient_statistics']
    n = payload['question_count']
    k = payload['source_cluster_count']
    assert len(clusters) == k
    assert [row['source_rank'] for row in clusters] == list(range(k))
    counts = np.array([row['question_count'] for row in clusters], dtype=np.int64)
    assert np.all(counts > 0) and counts.sum() == n
    exact_checks += 3
    matrix = {subject: {metric: np.array([row['subjects'][subject][metric] for row in clusters], dtype=np.float64)
                        for metric in metric_map}
              for subject in subjects}
    summary = {}
    for subject in subjects:
        saved = report['results'][dataset]['scores'][subject]
        assert saved['n'] == n and saved['source_videos'] == k
        exact_checks += 2
        aggregate = {'questions': n}
        for metric, (key, scale) in metric_map.items():
            vector = matrix[subject][metric]
            assert np.isfinite(vector).all()
            if metric != 'gold_option_nll':
                assert np.all(vector == np.floor(vector)) and np.all((vector >= 0) & (vector <= counts))
                exact_checks += 1
                aggregate[metric + '_count'] = int(vector.sum())
            value = math.fsum(vector.tolist()) / n * scale
            same(value, saved[key], (dataset, subject, key))
            aggregate[key] = value
        summary[subject] = aggregate
    # The released source ranks preserve the exact lexicographic original order.
    rng = np.random.default_rng(23)
    sampled = rng.integers(k, size=(4000, k))
    sample_denominators = counts[sampled].sum(axis=1)
    pairs = {}
    for name, saved_metrics in report['results'][dataset]['paired_source_cluster'].items():
        left, right = name.split('_minus_')
        pair = {}
        for target, raw, scale in [('nll', 'gold_option_nll', 1.),
                                   ('strict_accuracy_pp', 'strict_correct', 100.),
                                   ('option_accuracy_pp', 'choice_correct', 100.)]:
            differences = matrix[left][raw] - matrix[right][raw]
            point = math.fsum(differences.tolist()) / n * scale
            distribution = differences[sampled].sum(axis=1) / sample_denominators * scale
            interval = np.quantile(distribution, [.025, .975]).tolist()
            saved = saved_metrics[target]
            assert saved['n'] == n and saved['source_clusters'] == k
            assert saved['bootstrap_samples'] == 4000 and saved['seed'] == 23
            exact_checks += 4
            same(point, saved['delta_left_minus_right'], (dataset, name, target, 'point'))
            for actual, expected in zip(interval, saved['ci95']):
                same(actual, expected, (dataset, name, target, 'ci'))
            pair[target] = {'delta_left_minus_right': point, 'ci95': interval}
        pairs[name] = pair
    results[dataset] = {'questions': n, 'source_clusters': k, 'scores': summary, 'paired_source_cluster': pairs}
primary_keys = ('conserved_minus_none', 'conserved_minus_unnormalized')
primary_passed = all(results['nextqa']['paired_source_cluster'][key]['nll']['ci95'][1] < 0 for key in primary_keys)
assert primary_passed == report['primary']['passed']
exact_checks += 1
result = {'passed': True, 'scope': 'Anonymous source-cluster sufficient-statistic replay only; no raw-logit, raw-token, tensor or model re-audit.',
          'manifest_files_verified': len(verified), 'verified_files': verified,
          'numeric_comparisons': comparisons, 'exact_checks': exact_checks,
          'max_absolute_numeric_error': max(errors), 'mismatches': [],
          'bootstrap': {'samples': 4000, 'seed': 23, 'question_weighted': True, 'source_rank_order_preserved': True},
          'primary_passed': primary_passed, 'results': results,
          'limits': ['Task/category macros cannot be independently reconstructed from this source-only aggregate release; no task-stratified aggregates are exported.',
                     'Checkpoint file, raw-logit, tokenizer and observation/context audits ran separately on A100; this analysis does not repeat them.'],
          'project_or_model_imported': False, 'replay_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(OUT / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
print(json.dumps({key: result[key] for key in ('passed','manifest_files_verified','numeric_comparisons','exact_checks','max_absolute_numeric_error','primary_passed','mismatches')}))
for dataset in results:
    print(dataset, json.dumps(results[dataset]['scores']))
    for pair in results[dataset]['paired_source_cluster']:
        print(dataset, pair, json.dumps(results[dataset]['paired_source_cluster'][pair]))
