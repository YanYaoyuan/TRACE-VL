# Paired scale curriculum: A100 data preparation

This data-only module expands the already normalized, verified 39,997-question
TRAIN pool. It does not search NAS, extract/download media, create annotations,
run a model, or start training. No source import, test or executable has been run
on the authoring PC. Runtime preparation belongs on `VM-96-2-ubuntu` only.

## Frozen population and split

- The proposed 20,480 balanced target is unavailable from the frozen pool: the
  actual pool has 30,000 general and 9,997 temporal questions. The explicit
  availability decision freezes **16,384 unique questions**, 8,192/family and
  **1,024 global-batch-16 updates per arm**, with no automatic fallback or
  duplicated question padding. A selected cohort that fails media qualification is held intact;
  it is never silently dropped, replaced or downsized.
- New dev: **512 questions**, 256/family. Hash-split whole logical source groups
  before selection with seed 20261207 and a 10% source reserve. Every reserved
  dev source stays outside train, even if it is not among the final 512 dev QA.
  Declared earlier training sources cannot enter dev. Source aliases, identical
  media bytes and any existing camera/day fields are grouped together.
- Balanced selection round-robins source groups before taking a second QA from
  any source. Original IDs, question/options/answers, observation bounds and query
  times are retained. Existing original free-text answers are accepted if present
  in the frozen normalized pool. The current pinned pool was previously qualified
  as MC; this expansion does not claim newly collected explanations, dense temporal
  grounding, or risk/alert labels.
- Temporal/state/counting labels are retained exactly as supplied. Task counts
  and original answer types are reported. The corpus cannot create supervision
  that was absent upstream.

The pinned local pool completion authenticates the localized manifest; exact
original media hashes come from its `media_sha256` fields. Frozen heldout
manifests/media hashes are checked explicitly. An original pool exclusion
inventory can additionally be pinned as `pool.inherited_inventory` and carried
forward without another benchmark/NAS scan. Its availability is reported
explicitly; the preparer never invents an inherited exclusion receipt. These
checks are not perceptual deduplication or an audit of unknown foundation-model
pretraining.

## Binding and execution

The template's exact paths and file SHA256 values were checked on A100 before
freezing `config.json` in the immutable runtime release. Add any other actual project-training
manifests to `prior_training_manifests` before freezing. If an optional
`parent_probes` file is absent, set that entire field to `null`; current SHA/media
qualification still remains mandatory. Reused media indexes are optional, but
any listed index must be present and match its pinned SHA. No automatic path or
archive discovery occurs. The missing old NExT source `8850274965` is explicitly
excluded prospectively, rather than substituted after observing model results.

Run on A100 using stdlib Python and the host's ffprobe:

```bash
python3 PROPOSAL/data/prepare_scale.py --config PROPOSAL/data/config.json \
  --out /data/yyy/tracevl-runs/protected-state-scale20k-20261207-001/data
```

An optional `--inventory-only` first invocation checks all frozen inputs, known
media-file availability and train/dev capacity, then freezes selection without
probing media. Re-running the same command without that flag resumes the same
selection. Changing config/source inside the same output is rejected.

Qualification fresh-hashes selected media and checks current file stats, full
strict native PTS, original bounds, positive native FPS, native grid4 fit and
min4/cap128. Already qualified old-4k PTS can be reused only with exact SHA/stat
agreement. Other selected files are probed once with eight bounded CPU workers;
private `media-probes/` receipts make interrupted preparation resumable. This is
CPU data qualification. Current RGB/native/model parity remains the controller's
engineering admission check. It does not change the input policy.

## Output/controller contract

All outputs are private on A100:

- `train.jsonl`: sorted immutable unique original QA IDs, split `train`.
- `dev.jsonl`: fixed source-disjoint dev, split `val`.
- `train-media-index.json` and `dev-media-index.json`: `{"videos": {absolute_path:
  {"sha256": str, "bytes": int, "mtime_ns": int, "metadata": {"frames": [...],
  "streams": [...]}}}}`, compatible with `EvaluationMedia`.
- `selection.json`: source capacity, preselection rejection counts, train/dev IDs
  and exclusion-registry identities. `qualification.json`: aggregate frame/task/
  source counts, causal-span bins, historical-block counts, declared prior-training
  overlap and qualification limits. A long observation is not automatically proof
  that its question needs historical evidence.
- `complete.json`: written last, `complete=true`, `identity` binds preparer source
  SHA and config SHA; `files` binds every published file. Top-level fields:
  `train_manifest_sha256`, `train_media_index_sha256`, `dev_manifest_sha256`,
  `dev_media_index_sha256`, `train_examples`, `dev_examples`, `train_unique_ids`,
  `mixture_counts`, `source_split_disjoint=true`, `exact_byte_split_disjoint=true`,
  `selected_target`, `updates_per_arm`, `original4k_overlap_count`, and
  `protocol_policy="native-uniform-causal-cap128-min4-v1"`.

The controller must freeze the actual `complete.json` SHA only after successful
preparation. Both paired arms use its identical train manifest and media index,
the same common grid256 checkpoint and training order. Four A100 ranks use global
batch 16; the data stage neither constructs nor schedules GPU workers. Dev is for
fixed development reporting, with public OVO/StreamingBench protocols kept separate.
