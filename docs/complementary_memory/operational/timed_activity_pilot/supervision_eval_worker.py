"""One source-sharded evaluator per GPU for the mixed-supervision reader."""
import argparse
import fcntl
from pathlib import Path

import torch

from trace_vl.core_vlm import endpoint_reader_eval as ev
from trace_vl.core_vlm.data import sha256
from trace_vl.reservoir_capacity.supervisor import atomic_json

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, required=True)
p.add_argument('--slot', type=int, required=True)
a = p.parse_args()
inputs = ev.load_inputs(a.root)
assert sha256(__file__) == inputs['operational_code']['supervision_eval_worker.py']
lock = (a.root / f'.worker-{a.slot}.lock').open('a')
fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
plan = ev.read(a.root / 'plan.json')
assert plan['inputs'] == inputs['id']
sources = {s['source_group']: s for s in inputs['reference']['sources']}
torch.manual_seed(17)
torch.use_deterministic_algorithms(True)
torch.cuda.set_per_process_memory_fraction(.4)
config = inputs['checkpoints']['trained_reservoir']
assert ev.checked_checkpoint(Path(config['path']), config['receipt']['run']) == config['receipt']
assert ev.checkpoint_identity(inputs['reference']['model']) == inputs['reference']['model_identity']
bb = ev.Backbone(ev.BackboneConfig(name=inputs['reference']['model'], dtype='bfloat16', local_files_only=True),
                 ev.StreamConfig(pixels_per_frame=inputs['reference']['pixels']), device='cuda:0')
bb.add_lora(8, 16, dropout=0., adapter=str(Path(config['path']) / 'adapter'))
bb.model.eval().requires_grad_(False)
state = {'stage': 'running', 'completed': 0}
try:
    for task in plan['slots'][a.slot]['tasks']:
        group = task['source_group']
        state['source_group'] = group
        atomic_json(a.root / f'worker-{a.slot}.json', state)
        ev.evaluate_source(bb, inputs, sources[group], a.root / 'trained_reservoir', 'trained_reservoir')
        state['completed'] += 1
    state['stage'] = 'completed'
except BaseException as exc:
    state.update(stage='held_or_failed', error=type(exc).__name__ + ': ' + str(exc))
    raise
finally:
    atomic_json(a.root / f'worker-{a.slot}.json', state)
