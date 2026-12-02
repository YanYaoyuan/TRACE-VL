# Independent NExT development preparation

This CPU preparation consumes the pinned original NExT validation CSV (4,996 questions / 570 source videos) and **only** the official `videos.zip`. No LLaVA-derived cut is substituted for a full-endpoint question. It prepares a new development cohort, not an untouched final test or an official overall score.

The script excludes explicit canonical NExT numeric IDs and the frozen preparation helper's aliases from the pinned 39,997-QA and balanced 4,096-QA training manifests, the old 200-source NExT development manifest, and discovered prior `run.json` video inventories. Exact-byte hashes are checked too. Count-only/ID-only runs are resolved through their original manifests where possible; opaque runs hold preparation for schema review. Unclassified video inventories conservatively block both training and development categories.

Before selection, official ZIP members are copied to `/data`, verified by ZIP CRC and media SHA256, and probed for finite strictly increasing full-source PTS, positive measured FPS, at least 256 actual frames, and a native merged grid that fits grid4 at 65,536 pixels. Missing/ambiguous ZIP identities and technical eligibility exclusions are counted before the fixed source selection. Sources with identical media SHA256 are collapsed to a seed23 source-hash representative. At least 300 eligible independent exact-byte-distinct sources are required; the final cohort must contain 300 distinct media hashes.

The fixed source hash uses seed23. Each source supplies two native questions: one TN/TP/TC and one other type where both exist; absent types are filled deterministically from remaining native questions. Selection uses source/question IDs and task types, never answer values or model correctness. All questions retain their full-source offline endpoint.

After selecting 300 sources / 600 questions, every selected source must pass full FFmpeg decode with exact probe/decode frame-count agreement. Any selected failure holds the entire cohort without replacement. Cached extraction/probes and fixed selection support interrupted runs; a published binding is immutable and reverified on resume.

Run the focused CPU contracts and preparation **on A100**, using the existing venv because the exact admitted alias helper imports project dependencies. No model is constructed or run, and no GPU is used:

```bash
CUDA_VISIBLE_DEVICES='' /data/yyy/TRACE-VL/.venv/bin/python -B -m unittest discover \
  -s STAGED_SOURCE -p test_prepare_cohort.py
CUDA_VISIBLE_DEVICES='' /data/yyy/TRACE-VL/.venv/bin/python -B \
  STAGED_SOURCE/prepare_cohort.py
```

Default output: `/data/yyy/tracevl-data/f-bottleneck-nextqa-dev-20261202-001`.

Private annotations, identifiers, exposure snapshots, selection, actual media and detailed errors stay under that mode0700 directory. `manifest.jsonl`, `media-index.json` and `binding.json` feed the frozen-F runtime. Mutable `status.json` reports only `preparing`, `complete` or `held`, a timestamp, and a sanitized hold code; the controller can stop promptly on preparation failure. A duplicate preparer does not overwrite an active owner's status. Only anonymous qualification/status metadata should be exported.

The exclusion audit covers known explicit aliases and exact bytes. It makes no claim about foundation-model pretraining or perceptual/semantic near duplicates. All sources used here become development-exposed. The later inference diagnostic changes frame/token budgets and the input distribution; null or negative results cannot rule out information loss under a suitably adapted reader.

On the authoring PC only source writing and AST parsing were performed. No project tests, lint, imports or models were run there.
