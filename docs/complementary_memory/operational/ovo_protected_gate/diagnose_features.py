"""Gold-free stored-feature shift diagnostic; no fitting or model forwards."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(root):
    inputs = read(root / 'inputs.json')
    training = Path(inputs['gate_root'])
    gate = read(training / 'gate.json')
    assert sha(training / 'gate.json') == inputs['gate_sha256']
    means, scales, coefficients = [np.asarray(gate[key], dtype=np.float64)
                                   for key in ('means', 'scales', 'coefficients')]
    names = gate['feature_names']
    domains = {'native_train': [], 'native_validation': [], 'OVO_MC': []}
    for path in (training / 'features').glob('*.json'):
        source = read(path)
        key = 'native_train' if source['split'] == 'train' else 'native_validation'
        for q in source['questions']:
            domains[key].append([*q['recent']['features'], *q['history']['features']])
    entropy_routes, total_decisions = [], []
    for path in (root / 'full/sources').glob('*.json'):
        source = read(path)
        assert source['inputs'] == inputs['id'] and source['completed']
        for q in source['questions']:
            domains['OVO_MC'].append([*q['features']['recent']['features'],
                                      *q['features']['history']['features']])
            entropy_routes.append(q['entropy_use_history'])
            total_decisions.append(q['decision'])
    assert [len(domains[key]) for key in domains] == [640, 160, 674]
    arrays, output = {}, {}
    groups = {'recent_projection': list(range(32)), 'history_projection': list(range(35, 67)),
              'recent_entropy': [32], 'history_entropy': [67],
              'recent_top1': [33], 'history_top1': [68],
              'recent_gap': [34], 'history_gap': [69]}
    for domain, vectors in domains.items():
        x = np.asarray(vectors, dtype=np.float64)
        z = (x - means) / scales
        contributions = z * coefficients
        utility = contributions.sum(1) + gate['intercept']
        assert np.isfinite(x).all() and np.isfinite(utility).all()
        arrays[domain] = (x, z, contributions, utility)
        output[domain] = {'questions': len(x), 'predicted_utility_quantiles':
            dict(zip(['min', 'p05', 'p25', 'median', 'p75', 'p95', 'max'],
                     np.quantile(utility, [0, .05, .25, .5, .75, .95, 1]).tolist(), strict=True)),
            'history_chosen': int((utility > gate['threshold']).sum()),
            'mean_absolute_standardized_feature': float(np.abs(z).mean()),
            'mean_largest_absolute_standardized_feature_per_question': float(np.abs(z).max(1).mean()),
            'fraction_feature_entries_outside_three_TRAIN_std': float((np.abs(z) > 3).mean()),
            'mean_entropy_history_minus_recent': float((x[:, 67] - x[:, 32]).mean()),
            'mean_utility_contribution_by_group': {key: float(contributions[:, ids].sum(1).mean())
                                                  for key, ids in groups.items()}}
    mc = arrays['OVO_MC']
    for actual, saved in zip(mc[3], total_decisions, strict=True):
        assert abs(actual - saved['predicted_utility']) < 1e-10
        assert bool(actual > gate['threshold']) == saved['use_history']
    assert all(d['use_history'] for d in total_decisions)
    signed_shift = mc[2].mean(0) - arrays['native_train'][2].mean(0)
    top = np.argsort(np.abs(signed_shift))[-12:][::-1]
    changes = [{'feature': names[i], 'coefficient': float(coefficients[i]),
                'TRAIN_mean': float(means[i]), 'TRAIN_std': float(scales[i]),
                'OVO_mean': float(mc[0][:, i].mean()), 'OVO_mean_z': float(mc[1][:, i].mean()),
                'mean_utility_shift_contribution': float(signed_shift[i])} for i in top]
    result = {'inputs': inputs['id'], 'gate_sha256': inputs['gate_sha256'],
              'gate_intercept': gate['intercept'], 'gate_threshold': gate['threshold'],
              'domains': output, 'largest_signed_mean_utility_shift_contributions': changes,
              'OVO_entropy_history_choices': int(sum(entropy_routes)),
              'OVO_learned_history_choices': int(sum(d['use_history'] for d in total_decisions)),
              'model_forwards': 0, 'gate_parameter_updates': 0, 'OVO_answer_labels_accessed': False,
              'scope': 'Post-hoc descriptive feature-shift decomposition, not a causal attribution or a tuned new routing result.'}
    (root / 'feature-drift-diagnostic.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    main(p.parse_args().root)
