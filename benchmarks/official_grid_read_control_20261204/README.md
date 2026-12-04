# Supplemental fixed-weight grid-read public control

This prospectively frozen supplement is selected **after seeing the completed
three-subject full-read scores**. It adds only `grid_grid`: the same final256
grid-trained weights read through their trained4x4-history/recent2-dense
interface. All3035 original OVO inputs, prompts, source frames, raw8 generation
and pinned scoring formula remain unchanged. No new training, memory module,
gain threshold or automatic architecture decision is introduced.

Source-only authoring: AST/hash review only. No package/project/model imports,
tests, media, remote operations or commits ran locally. Root must run all six
controller/statistics and five runtime contracts on A100, followed by one actual
GG13-fresh-cache TRAIN admission before benchmark inference.

```bash
/data/yyy/TRACE-VL/.venv/bin/python -B EXACT-COMMITTED-controller.py --commit EXACT40HEX
```

The bootstrap stages this complete package by exact `git show` without changing
the checkout, then detaches a finite controller. Defaults:
`/data/yyy/tracevl-official-grid-read-control-20261204-001` for staged source and
`/data/yyy/tracevl-runs/official-grid-read-control-20261204-001` for outputs.
Stage/output identity and launch records are immutable; a duplicate bootstrap
reports the existing launch rather than retrying silently.

Before model work, the controller authenticates the old completion `dc53...`,
score `dab4...`, final audit `c73...`, complete input manifest `8329...`, all
three old run files and a byte-hash snapshot of all9105 old raw predictions.
The snapshot is checked again before/after final scoring. Old score/raw files
are never edited or relabeled. CPU contracts run with empty CUDA visibility;
model phases use the existing offline Torch environment. Four A100s must be
idle with30GiB free; no unrelated process is stopped.

The finite sequence is CPU contracts → single GPU0 GG TRAIN admission → publish
the complete immutable new run identity on CPU → four GG shards → verify3035
coverage → unchanged raw scorer and paired analysis. Publication precedes GPU
workers, avoiding the old shared `run.json` creation race. The inherited decode
deadline stays1800seconds; the separate whole GG population phase is bounded
at7200seconds. Owned child groups are stopped on error/timeout. Private logs
and `status.json` expose actual phase/PIDs without partial quality summaries.

The runtime reuses `/data/yyy/tracevl-runs/official-full-evaluation-20261203-001/features`
with unchanged dense sampling/cache identity. Every public GG request must
have one existing cache hit and zero writes; unexpected cache-key drift holds
the run instead of silently repeating cold preprocessing. TRAIN admission still
requires its own natural cold-write/warm-hit checks. The exact grid LoRA digest
remains `26929bda...`; official prompts use free-text packing without the
internal development MC suffix or reference-answer fields.

The final report requires all3035 GG decisions first. It replays saved GF and
FF scores exactly, compares actual observations/clocks with GG, and records
actual prefix/visual-token costs. Primary is **GF−GG**, holding weights and
frames fixed while changing input detail/tokens/compute. **FF−GG** is secondary
and changes both training and interface. Paired percentile intervals use all644
original source records, including both formerly held sources, grouped by their
exact source bytes into642 clusters;4000 draws, seed23. Every replicate applies
the unchanged official mean of three category task macros; undefined empty-task
draws are bounded/redrawn and counted. No question-weighted substitution occurs.

`GG_warm_cache_timing` measures new request end-to-end time including hashes,
metadata, warm-feature load, prefix and generation, excluding model load/queue.
It is reported separately from token costs; prior GF lacks comparable per-unit
timers, so no paired GF latency speedup is invented. The supplement and its
intervals are exploratory and unadjusted, with broader training/common-origin
purity still unverified. It makes no new architecture, continuous-memory,
official-submission or venue claim.

Outputs: private old9105 hash baseline, `TRAIN-admission/admission-receipt.json`,
`grid_grid/run.json`,3035 immutable raw units, `final-report.json`, and anonymous
`export/completion.json`. `run_benchmark.py --publish-only` is CPU-only;
normal shards refuse to start unless that exact identity already exists.
