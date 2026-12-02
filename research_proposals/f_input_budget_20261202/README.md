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

**Initial A100 admission passed; revised scope awaiting execution.** Four
real TRAIN geometries passed exact native/checkpoint checks in the initial
package, including the256-frame full case. Its global NAS archive audit then
held on malformed legacy metadata. No development question was scored. The
scope revision above was fixed before scoring; it does not waive an unknown
archive or call it unexposed. The new metadata contract receives fresh A100
checks in isolated output directories. Original proofs and failed runs remain.
Only source/JSON/AST operations ran on the authoring PC.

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

The intended quality root is
`/data/yyy/tracevl-runs/f-input-budget-20261202-002`; the data root is
`/data/yyy/tracevl-data/f-bottleneck-nextqa-dev-20261202-002`.
Raw questions, media mappings and predictions stay on A100.
