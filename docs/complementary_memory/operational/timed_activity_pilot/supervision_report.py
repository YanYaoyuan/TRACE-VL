"""Complete mixed128-minus-native128 evaluation using the established reducer."""
from pathlib import Path

from trace_vl.core_vlm import endpoint_reader_eval as ev
from paired_report import _analysis, _collect

BASELINE = Path('/data/yyy/tracevl-runs/frozen-ingest-pair-eval-3388f63-001')


def report(root):
    root = Path(root)
    inputs, old = ev.load_inputs(root), ev.load_inputs(BASELINE)
    assert ev.sha256(BASELINE / 'report.json') == '1c3b110ac14185345f459e77c00409b55a59bc3abe19a25df4ca300574dcef19'
    assert inputs['reference'] == old['reference']
    a, aa, ah = _collect(BASELINE, old, 'shared')
    b, ba, bh = _collect(root, inputs, 'trained_reservoir')
    # Internal labels reuse an already regressed numeric reducer only. Both
    # physical architectures here use a single shared ingestion/query adapter.
    raw = _analysis(inputs['reference'], {'shared': a, 'frozen': b})
    analysis = {}
    for delay, value in raw.items():
        value['arms'] = {key.replace('shared/', 'native128/').replace('frozen/', 'mixed128/'): result
                         for key, result in value['arms'].items()}
        value['mixed_minus_native'] = value.pop('frozen_minus_shared')
        analysis[delay] = value
    result = {'completed': True, 'inputs': inputs['id'], 'sources': 77, 'questions': 385,
              'primary': '300s same-Reservoir option-normalized NLL, mixed128 minus matched native128',
              'analysis': analysis, 'official_benchmark': False,
              'architecture': 'Both arms use shared ingestion/query weights; no learned writer is tested.',
              'scope': 'Reused anchored-state development cohort, single seed, weak time-indexed caption auxiliary. '
                       'Added answer tokens change native/auxiliary weighting and compute; no verified grounding or novelty claim.',
              'prediction_receipt_sha256': {**ah, **bh},
              'peak_evaluation_allocated_gib': max(audit['peak_allocated_gib'] for audit in [*aa, *ba])}
    ev.write_json(root / 'report.json', result)
    return result
