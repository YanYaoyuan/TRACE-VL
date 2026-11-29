"""Prepare weak timed-caption auxiliary QA; never alter the native control."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from trace_vl.core_vlm import timed_supervision
from trace_vl.core_vlm.train_endpoint_reader import causal_indices


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--annotations-sha256', required=True)
    parser.add_argument('--native-manifest', type=Path, required=True)
    parser.add_argument('--native-sha256', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--allow-weak-labels', action='store_true')
    args = parser.parse_args()
    if sha(args.annotations) != args.annotations_sha256 or sha(args.native_manifest) != args.native_sha256:
        raise ValueError('pinned annotation/native input bytes changed')
    records = json.loads(args.annotations.read_text())
    auxiliary, stats = timed_supervision.build_activity_aux(records, allow_weak_labels=args.allow_weak_labels)
    native_bytes = args.native_manifest.read_bytes()
    native = [json.loads(line) for line in native_bytes.splitlines() if line.strip()]
    reference = {}
    for row in native:
        if row['split'] != 'candidate_train_scale' or row['evidence_intervals'] is not None:
            raise ValueError('native control must remain weak native endpoint QA')
        if row['source_id'] in reference:
            old = reference[row['source_id']]
            if any(row[k] != old[k] for k in timed_supervision.SOURCE_FIELDS):
                raise ValueError('native source identity is inconsistent')
        reference[row['source_id']] = row
    if set(reference) != {r['source_id'] for r in records}:
        raise ValueError('timed audit and native training cohorts differ')
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if type(tokenizer.eos_token_id) is not int:
        raise ValueError('known EOS required for answer-token budget')
    observed, rejected, accepted = {}, [], []
    for row in auxiliary:
        old = reference[row['source_id']]
        if any(row[k] != old[k] for k in timed_supervision.SOURCE_FIELDS):
            raise ValueError('derived QA changed source/media/endpoint identity')
        tokens = tokenizer.encode(row['answer'], add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(tokens) > 512:
            rejected.append({'id': row['id'], 'reason': 'answer_exceeds_512_tokens'})
            continue
        key = row['source_id']
        if key not in observed:
            if sha(row['metadata']) != row['metadata_sha256']:
                raise ValueError('actual PTS metadata changed')
            metadata = json.loads(Path(row['metadata']).read_text())
            pts = np.array([float(f['best_effort_timestamp_time']) for f in metadata['frames']])
            observed[key] = pts[causal_indices(pts, row['query_time'])].reshape(-1, 2)
        start, end = row['evidence_intervals'][0]
        hits = np.flatnonzero((observed[key][:, 0] >= start) & (observed[key][:, 1] <= end))
        if not len(hits):
            rejected.append({'id': row['id'], 'reason': 'no_complete_sampled_block_in_annotation'})
            continue
        accepted.append({**row, 'evidence_sampled_steps': hits.tolist(), 'answer_tokens_including_eos': len(tokens)})
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / 'native-control.private.jsonl').write_bytes(native_bytes)
    aux_path = args.out / 'activity-aux.private.jsonl'
    mixed_path = args.out / 'native-plus-activity.private.jsonl'
    aux_path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in accepted))
    mixed_path.write_bytes(native_bytes + (b'' if native_bytes.endswith(b'\n') else b'\n') + aux_path.read_bytes())
    (args.out / 'rejections.json').write_text(json.dumps(rejected, indent=2) + '\n')
    report = {'completed': True, 'native_sources': len(reference), 'native_QA': len(native),
              'candidate_auxiliary_QA': len(auxiliary), 'accepted_auxiliary_QA': len(accepted),
              'mixed_QA': len(native) + len(accepted), 'rejected_auxiliary_QA': len(rejected),
              'candidate_summary': stats, 'model_tokenizer': args.model,
              'source_ids_and_native_control_unchanged': True, 'all_aux_has_sampled_evidence_block': True,
              'manifest_sha256': sha(mixed_path), 'native_control_sha256': sha(args.out / 'native-control.private.jsonl'),
              'auxiliary_sha256': sha(aux_path), 'annotations_sha256': args.annotations_sha256,
              'module_sha256': sha(timed_supervision.__file__), 'script_sha256': sha(__file__),
              'media_root': str(args.native_manifest.parent / 'videos'),
              'training_started': False, 'official_benchmark': False,
              'scope': 'Weak time-indexed activity caption auxiliary; grounding and memory necessity are unverified.'}
    if report['native_control_sha256'] != args.native_sha256:
        raise ValueError('native control was altered')
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
