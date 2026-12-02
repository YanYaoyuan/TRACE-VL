# Documented-lineage-disjoint NExT development preparation — v3

This CPU-only, outcome-blind preparer supports the frozen-F input-budget
experiment. Its claim is deliberately restricted to the documented current-F
training lineage, registered mainline development and discovered local run
manifests. **It does not certify that the project has never seen these sources.**
The unknown NAS legacy-archive audit remains incomplete. This scope is fixed
prospectively before any development model score, not selected from results.

## Exact exposure registry

The complete 39,997-QA TRAIN manifest is the documented current-F lineage's
conservative source superset. The balanced4,096 manifest strengthens this
binding. The old200-source/1,744-QA NExT development population is excluded too.
All three manifest paths and SHA256 values remain pinned exactly as before.
The preparer additionally discovers and reads every registered local
`run.json` under `/data/yyy/tracevl-runs`. Unclassified local inventories block
both training and development categories; count/ID-only runs are resolved through
pinned manifests where possible, and malformed or unresolved local metadata
holds preparation. No known source exclusion has been removed.

There is **no global recursive NAS run-tree traversal** in this version.
Historical NAS records outside the registry are not certified. Explicit pinned
CSV/manifests and the official video ZIP still reside on NAS and are read by
address; this is distinct from auditing its entire historical run tree.

The purpose is `documented-lineage-disjoint-development`, with these explicit
binding/qualification fields:

- `exposure_scope`: `documented-current-F-lineage-plus-documented-mainline-development-v1`
- `independent_from_current_F_training_and_documented_development`: true
- `project_wide_exposure_audit_complete`: false
- `project_unknown_legacy_archive_audit_pending`: true

The old `independent_from_prior_training_and_development` flag is not emitted.
A scope validator rejects adding that broad claim or claiming a completed
project-wide audit. Overlap counters use `documented_training_*` and
`documented_development_*` names, never an unqualified project-wide zero.

## Unchanged data and selection rules

Use the pinned official NExT validation CSV (4,996 QA/570 sources) and original
`videos.zip` only. Preserve the native full-video endpoint and original QA text,
options and labels. Canonical numeric IDs/known aliases and exact byte hashes
exclude registered training/development exposure. All candidates receive actual
PTS/FPS/geometry and media-hash checks before source selection. Require at least
256 distinct eligible frames and a fitting4×4 merged grid at65,536 pixels.
Collapse identical media bytes with a deterministic representative first.

Freeze300 distinct sources by seed23 source hashes, with two native questions
per source: one temporal TN/TP/TC and one other when available, deterministic
fill otherwise. Answers and model performance do not select the population.
Selected sources then undergo complete independent decoding. A failed selected
source is held without replacement; no per-arm row dropping or fallback applies.
All600 questions and the same source population serve every input-budget arm.

The default output remains
`/data/yyy/tracevl-data/f-bottleneck-nextqa-dev-20261202-002`, which has not yet
been populated by this v3 preparer. Existing predecessor artifacts are retained;
this is not automatic migration of an older preparation identity.

## Manifest discovery and execution

`run_discovery.py` retains v2's coverage-preserving GNU
`find -P RESOLVED_ROOT -name run.json -print0` without directory, filesystem or
file-type pruning. Only matching paths receive the prior glob's `exists()`
filter, preserving its handling of dangling file links. Hidden/deep real
folders remain traversed; directory links are not followed. Sorted results
then use the unchanged resolution, alias, hash and classification logic.

The actual find binary/version/hash enters the preparation identity and
qualification. Traversal stdout/stderr, command and return-code records stay
private. Nonzero exit, stderr, timeout or truncated NUL output holds rather
than accepting a partial local exposure inventory. The per-root budget is600s.

Run on A100 with the existing project venv and `CUDA_VISIBLE_DEVICES=''`:

```bash
CUDA_VISIBLE_DEVICES='' /data/yyy/TRACE-VL/.venv/bin/python -B -m unittest -q test_prepare_cohort
CUDA_VISIBLE_DEVICES='' /data/yyy/TRACE-VL/.venv/bin/python -B prepare_cohort.py --workers 4
```

The examples must execute from this source directory. The venv is required because the exact pinned alias helper imports
project dependencies, without constructing a model. Media is CRC/hash-verified
and copied to `/data`; no derived LLaVA clip fallback is allowed.

Ten focused CPU contracts are authored, including the v2 discovery-equivalence
fixture and a new guard rejecting broad untouched/project-wide claims. Only
AST parsing and source/hash inspection ran on the authoring PC. No project
imports, tests, models, media operations or A100 commands ran there.

Final outputs are `manifest.jsonl`, `media-index.json`, scoped
`qualification.json` and `binding.json`, and public `status.json` phases.
Raw questions, source/exposure maps, malformed-metadata details and media stay
private on A100. Source disjointness is not a foundation-pretraining or
perceptual-near-duplicate purity certificate; these are exploratory development
results, not an untouched official overall benchmark score.
