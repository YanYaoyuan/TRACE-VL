# Frozen-F input-budget diagnostic — 2 December 2026

**Prospective scope revision, before any development scoring:** source
disjointness is certified against the documented current-F training lineage,
documented mainline development registry and discovered local run manifests.
The project-wide legacy NAS archive audit is incomplete. The binding and final
report explicitly retain that limit and reject a project-wide untouched claim.

The completed difference adapter T is retired. Preserve the latest native F
checkpoint and measure whether that reader can exploit additional temporal or
spatial evidence on a new development population. No new module or model
training is scheduled by this package.

## Fixed model and four inputs

All cells load the same authenticated final F checkpoint from
`ordered-visual-continuation-20261201-001/train/F/checkpoint-000256`, parameter
digest `d5992f31936c5c8e9b05c52578f5439f048736a9664991b6fb35fd8a53b20878`.
The unchanged c255 source release supplies native features, packing, positions,
the Torch backend and fresh-cache raw greedy generation.

| Arm | Distinct sampled frames | Historical representation |
|---|---:|---|
| A128_grid4 | 128 | Existing 4×4 pooling per two-frame block |
| B128_full | 128 | Native dense features |
| C256_grid4 | 256 | Existing 4×4 pooling per two-frame block |
| D256_full | 256 | Native dense features |

The two most recent blocks remain native dense features in every cell. At a
given frame count, grid/full use identical actual frames and dense feature
cache entries. Across frame counts, standard uniform samples are not nested,
and the recent four sampled frames can change. Thus the temporal factor tests
the total sampling budget, including recent timing; it does not isolate old
history coverage alone. Record actual frames, grids, visual/prefix tokens,
cache behavior, memory and end-to-end/LM-call timings.

This is an **inference-interface sensitivity experiment**. F was trained at
grid4 with at most128 frames. A gain shows usable headroom for this frozen
reader; a null or negative result cannot rule out a compression or sampling
bottleneck after matched training. More frames/tokens also consume more
computation. No new-architecture benefit, equal-budget advantage or continuous
stream memory is established by this diagnostic.

## Independent development data

The data preparer uses the pinned official NExT-QA validation CSV and its full
original-video ZIP. It excludes documented current-F training/mainline
development sources and local run inventories by explicit aliases/canonical
IDs and exact media bytes. It checks
actual PTS, at least256 distinct frames, grid4 feasibility and duplicate media
before a fixed hash selection of300 sources. Two native questions per source
prefer one temporal and one other task when available. Selected sources then
undergo complete independent decoding; a failed selected source is held and
is not replaced. All600 native endpoint questions remain fixed across cells.

No score, correctness flag or NLL participates in selection. The official test
CSV and reserved OVO sources are not consumed. The receipt limits independence
to the stated registry: unknown legacy NAS runs, foundation pretraining and
perceptual duplicates are not certified. This population becomes exploratory
development data, not a project-wide untouched or official final score.

## Execution and current readiness

**Completed at 11:26:46 China time on 2 December.** All four 600-question
populations finished before quality analysis. At 128 frames, full history
improved strict accuracy from 80.167% to 83.833%, +3.667 pp [1.500, 6.000],
and NLL by −0.09955 [−0.14327, −0.05716]. Mean prefix tokens and LM generation
time increased by 2.72× and 1.77×. Increasing full-history sampling to 256 frames
has no established benefit in this frozen-checkpoint diagnostic. Prioritize
detail-preserving historical compression for the next matched training study.
See the [completed report](../../reports/f-input-budget-20261202/COMPLETED_20261202.md)
and [2,400-output reconstruction](../../reports/f-input-budget-20261202/a100-final-integrity.json).
The scoped exposure and inference-interface limitations above remain unchanged.

The following launch and intermediate observations are retained as history.

**The scoped A100 queue started at 10:55:29 China time on 2 December.** The
isolated stage003 launch is pinned to commit
`aa51036b827e2e8eb4287825e5852c64c1fd319a`. All 10 data CPU contracts,
8 runtime CPU contracts and Ruff passed on A100. Fresh real TRAIN admission
for all four input geometries completed at 10:56:42, including 256-frame native
dense input. These are engineering checks of the frozen checkpoint, not new
model training or development quality results. The
[A100 admission receipt](../../reports/f-input-budget-20261202/a100-train-admission.json)
records the checks.

At 10:59:24, all 370 candidates were eligible and the fixed 300-source/600-question
population completed full decoding with no failures or replacements. Source
and exact-byte overlap with both declared exclusion categories is zero.
The four-GPU controller entered A128_grid4 evaluation at 10:59:28. The 11:00:24
snapshot confirms four active GPU workers; partial quality is not read.
The separate official-OVO MoviePy environment and six synthetic CFR/VFR clock
checks passed; an eight-real-clip cost sample is pending. No official quality
score is available. See the [anonymous data receipt](../../reports/f-input-budget-20261202/a100-data-qualification.json).

The documented-lineage scope above was fixed before scoring. The earlier
global NAS archive audit held on malformed legacy metadata; those unknown
records remain unresolved and are not certified unexposed. Original proofs
and failed runs remain. Only source/JSON/AST operations ran on the authoring
PC. See the [dated execution record](../../reports/f-input-budget-20261202/STARTED_20261202.md).

`stage_a100.py --commit EXACT_SHA` fetches only source bytes from the authorized
research checkout into an isolated directory and verifies the bundle hashes.
It runs the bound data CPU contracts and F/E9 checks on A100, then launches:

1. The four-worker CPU data preparer, with all media staged under `/data`.
2. The model controller, which runs its bound CPU contracts, prepares one
   unmodified TRAIN fixture and admits all four geometries on the four A100s.
   The baseline must exactly reproduce F prefix, native positions and raw
   full-vocabulary generation. It releases GPUs while awaiting qualified data,
   then evaluates four complete populations and reports paired source-cluster
   intervals plus the predeclared factorial interaction.
3. A separate bounded CPU diagnosis of the two held official OVO sources.
   This does not waive holds, rewrite timestamps or produce official scores.

All four populations must complete before quality analysis. There is no
automatic training expansion, arm selection, row dropping or OOM fallback.
Background tasks use detached owned process groups, resumable fixed outputs
and private logs. Existing launches are not automatically restarted; unrelated
processes are never stopped.

The completed quality root is
`/data/yyy/tracevl-runs/f-input-budget-20261202-002`; the data root is
`/data/yyy/tracevl-data/f-bottleneck-nextqa-dev-20261202-002`.
Raw questions, media mappings and predictions stay on A100.
