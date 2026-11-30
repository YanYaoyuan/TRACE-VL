"""A100 CPU integrity audit of completed joint-QA checkpoints, not a quality test."""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path('/data/yyy/tracevl-runs/t1-mainline-20261130-001')
sys.path.insert(0, str(ROOT / 'source/src'))


def audit(arm):
    import torch

    from trace_vl.core_vlm.data import sha256
    from trace_vl.core_vlm.train import checked_checkpoint, sample_indices

    folder = ROOT / 'train' / arm
    run = json.loads((folder / 'run.json').read_text())
    status = json.loads((folder / 'status.json').read_text())
    checkpoint = folder / 'checkpoint-000128'
    receipt = checked_checkpoint(checkpoint, run['id'])
    assert status['completed'] and status['update'] == receipt['update'] == 128
    metrics = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines()]
    assert [m['update'] for m in metrics] == list(range(1, 129))
    cfg = run['config']
    assert run['world_size'] == 4 and cfg['microbatch_size'] == 1 and cfg['accumulation'] == 4
    assert cfg['steps'] == 16 and cfg['recent_dense_steps'] == 2 and cfg['pool_grid'] == [4, 4]
    selected = []
    for index, row in enumerate(metrics):
        expected = [[run['ids'][i] for i in sample_indices(
            len(run['ids']), index, 4, 4, rank, cfg['seed'])] for rank in range(4)]
        assert row['question_ids_by_rank'] == expected
        assert row['effective_batch_size'] == 16
        selected.extend(identity for values in expected for identity in values)
        assert all(math.isfinite(row[key]) and row[key] > 0 for key in (
            'lora_gradient_norm_after_clip', 'lora_parameter_update_l2'))
        if arm != 'plain':
            assert all(math.isfinite(row[key]) and row[key] > 0 for key in (
                'temporal_gradient_norm_after_clip', 'temporal_parameter_update_l2'))
        if arm == 't1' and index:
            assert all(math.isfinite(v) and v > 0 for v in row['temporal_inner_gradient_norms_after_clip'].values())
    assert len(selected) == len(set(selected)) == 2048
    for name, digest in run['code'].items():
        assert sha256(ROOT / 'source/src/trace_vl/core_vlm' / name) == digest
    initial = json.loads((folder / 'initialization.json').read_text())
    state = torch.load(checkpoint / 'training.pt', map_location='cpu', weights_only=True)
    assert len(state['rng']) == 4 and state['update'] == 128 and state['optimizer']['state']
    assert len(state['metrics']) == 128
    assert all('lora_' in name or name.startswith('temporal.') for name in state['parameters'])
    assert all(torch.isfinite(value).all() for value in state['parameters'].values())
    def mean(rows, key):
        return sum(row[key] for row in rows) / len(rows)
    return {
        'passed': True, 'arm': arm, 'run_id': run['id'], 'checkpoint': str(checkpoint),
        'checkpoint_parameter_digest': receipt['adapter_sha256'],
        'actual_updates': 128, 'qa_presentations': len(selected), 'distinct_QAs': len(set(selected)),
        'matched_seed_schedule_verified': True, 'saved_parameter_tensors': len(state['parameters']),
        'initial_parameter_groups': initial['parameter_groups'],
        'answer_ce_first8': mean(metrics[:8], 'answer_ce'),
        'answer_ce_last8': mean(metrics[-8:], 'answer_ce'),
        'sum_training_update_seconds': sum(row['seconds_per_update'] for row in metrics),
        'peak_allocated_gib': max(row['peak_allocated_gib_max'] for row in metrics),
        'last_inner_gradient_norms': metrics[-1].get('temporal_inner_gradient_norms_after_clip'),
        'scope': 'training integrity and real parameter updates; not held-out accuracy or architecture benefit',
        'observed_unix': time.time(),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=('t1', 'plain', 't0'))
    args = parser.parse_args()
    result = audit(args.arm)
    raw = (json.dumps(result, indent=2) + '\n').encode()
    (ROOT / ('training-audit-' + args.arm + '.json')).write_bytes(raw)
    print('TRAINING_AUDIT=' + json.dumps({'sha256': hashlib.sha256(raw).hexdigest(), 'result': result}))
