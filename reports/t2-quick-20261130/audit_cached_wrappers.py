"""A100 tokenizer-only regression over real frozen observations; no LM forward."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

from trace_vl.core_vlm.native import NativeLayout
from trace_vl.core_vlm.qa import VisualStep
from trace_vl.core_vlm.t2_native import recent_native_record


def run(root, cache_root, model):
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    config = json.loads((model / 'config.json').read_text())
    bb = SimpleNamespace(ids=lambda text: tokenizer(text, add_special_tokens=False)['input_ids'],
                         video_token=config['video_token_id'], vision_start=config['vision_start_token_id'],
                         vision_end=config['vision_end_token_id'])
    entries = layouts = 0
    rounded = []
    for branch in ('flow-features', 'train-features'):
        for path in sorted((cache_root / branch).glob('*/*/*.pt')):
            entry = torch.load(path, map_location='cpu', weights_only=True)
            steps = [VisualStep(tokens, tuple(entry['grid']), pair[-1], tuple(pair))
                     for tokens, pair in zip(entry['features'], entry['frame_times'], strict=True)]
            for qid, saved in entry['layouts'].items():
                layout = NativeLayout(saved['inputs'], entry['frame_times'], saved['question'], saved['audit'])
                row = {'native_layout': layout, 'query_time': entry['query_time']}
                recent, checked = recent_native_record(bb, steps, row)
                audit = checked['native_layout'].audit
                assert recent == steps[-2:]
                assert checked['query_time'] == row['query_time']
                for expected, displayed in zip(audit['timestamp_text_seconds'],
                                               audit['t2_timestamp_display_seconds'], strict=True):
                    if f'{float(expected):.1f}' != f'{displayed:.1f}':
                        rounded.append({'qid': qid, 'audit_time': expected, 'native_display': displayed})
                layouts += 1
            entries += 1
    if not entries or not layouts:
        raise ValueError('no actual cached128-frame observations were checked')
    result = {'passed': True, 'cache_entries': entries, 'native_layouts': layouts,
              'recent_rounding_ties': len(rounded), 'examples': rounded[:8],
              'scope': 'real tokenizer/record parsing only; no LM/model forwards or answer scoring'}
    (root / 'cached-wrapper-audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--cache-root', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.cache_root, args.model)
