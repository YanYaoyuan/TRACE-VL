# Fixed-grid256 history triad

This prospective supplement completes one controlled comparison: the same
trained grid256 weights read full sampled history, grid4 compressed history
with the last two blocks dense, or only those last two blocks. All3035 official
OVO decisions and their exact encoded MoviePy descriptors remain included.
The644 original source records, including both formerly held records, are
grouped by exact source bytes into642 bootstrap clusters.

This package was authored after earlier full-read quality was known and while
the independently frozen GG supplement was running. It reuses GG only after
its complete receipt. No partial GG quality is inspected. Its complete report
is hashed for preservation; the joint analysis waits for all three populations.
These are exploratory controls on a development-exposed public benchmark,
not an untouched confirmation of a new architecture. There is no new training.

## Fixed intervention and cost

- `grid_full_timed`: same grid256 checkpoint, all history dense; newly timed.
- `grid_grid`: the complete immutable GG run, all sampled history with grid4
  compression and the last two visual blocks dense; its timings are reused.
- `grid_recent`: the same checkpoint, only the last two completed sampled
  blocks/four frames dense. Historical native wrappers are removed by the
  frozen recent reader; original timestamp text is retained and compact native
  positions are recomputed.

The acquired observation in every arm is the same capped4..128 sampled
frames/pixels65536/dense feature-cache entry. Recent is four frames from this
existing observation, **not a newly sampled1fps recent-video pipeline**. The
factory selects recent with `mode=grid`; the actual recent prefix reports
`mode=full` because its selected blocks are dense. Consumed frame indices,
actual frame times, visual tokens and total prefix tokens are recorded for
each question. None of these readers carries LM state across questions.

The full timed rerun must exactly match the saved GF raw response, complete
generation dictionary (tokens and EOS included), observation, descriptor and
encoded clocks. A mismatch holds the run before writing that unit. Original
9105 predictions and complete GG3035 predictions/reports are hashed before
new GPU work and verified again before/after joint scoring; none are replaced.

All formal requests require the existing dense cache to report hit1/write0.
Warm latency uses the exact GG instrumentation: precheck the descriptor outside
the timer, synchronize CUDA, start monotonic immediately before `generate`,
synchronize CUDA after it and stop. The scope includes generate's clip hashes,
metadata, feature load, prefix construction and generation, and excludes model
initialization/queue wait/the outer precheck. Saved-GF replay verification is
outside that timer. Tokens and latency are reported separately. This is not an
end-to-end four-frame acquisition speed claim. GG, full and recent run in
sequential waves with fixed environment; order, system variation and different
LM prefix work limit causal interpretation of timing differences.

## Admission and execution

Only the new package is staged from an exact Git commit. The existing frozen
runtime, resource adapter, checkpoint, descriptor manifest, old reports and GG
package remain source/hash bound. The controller uses the completed original
pipeline's exact environment/owned-process cleanup helpers. It never takes over
unowned GPU processes.

1. Run every authored stdlib CPU contract on A100 with CUDA hidden; the manifest
   records the exact authored count. This may run while GG is active.
2. Wait for complete immutable GG, snapshot all old runs and GG, then wait for
   four idle A100s (at least30GiB free each).
3. Admit each new arm on TRAIN only: four label-free official prompt forms,
   all-vocabulary/direct/cold/warm/raw token/EOS parity,13 fresh-cache events,
   A-B-A isolation, and exact recent native-consumption parity. Benchmark
   questions and quality never enter admission.
4. Prepublish each immutable full3035 run identity on CPU; run four shards for
   full, then four for recent. Decoder timeout remains1800 seconds; each formal
   arm has a separate7200-second whole-phase bound. There are finite waits,
   private logs, locks and30-second non-quality progress heartbeats.
5. After all3 complete3035 populations, replay/bindings/cost validation and
   unchanged-baseline checks, run the pinned scorer and one joint analysis.

On A100, after the source commit exists:

```bash
cd /data/yyy/TRACE-VL
export TRACE_REV=EXACT_40_HEX_COMMIT
export TRACE_BOOTSTRAP="/data/yyy/tracevl-history-triad-bootstrap-${TRACE_REV}.py"
git show "$TRACE_REV:benchmarks/official_history_triad_20261204/controller.py" > "$TRACE_BOOTSTRAP"
/data/yyy/TRACE-VL/.venv/bin/python -B "$TRACE_BOOTSTRAP" --commit "$TRACE_REV"
```

Defaults stage into
`/data/yyy/tracevl-official-history-triad-20261204-001` and write only new outputs
under `/data/yyy/tracevl-runs/official-history-triad-20261204-001`.
The bootstrap returns the detached PID; `status.json` reports phase/child PIDs,
exit codes and completed counts without partial scores. A failed phase holds
for review; it does not launch duplicate retries or alter prior evidence.

## Interpretation fixed before these GPU arms

Report all three paired effects (full−compressed, full−recent,
compressed−recent), official overall/category task macros,4000 source-byte
cluster bootstrap draws with seed23, and private per-question answers,
correctness, bidirectional flips, consumed/acquired frame times, tokens and
latency. Backward/realtime/forward are task-category proxies for historical,
current and forward reasoning; actual question-level evidence dependency is
unknown unless separately annotated. Native temporal annotations and their
provenance are preserved; they are not invented frame-level evidence labels.
Intervals are exploratory and unadjusted for the three comparisons/categories.

Use the already specified three decision branches:

1. If full beats both compressed and recent, inspect older localized details in
   full-correct/compressed-wrong cases and the reverse-direction controls.
   Only supported mechanisms justify a later cheap-summary plus selective
   high-resolution readback pilot, under a matched total token budget with
   added computation reported separately.
2. If full and compressed are practically close and both beat recent, history
   is useful and the present compression may suffice; quantify savings before
   adding complexity. Here practical equivalence requires the entire paired
   95% interval inside the frozen exploratory±2pp margin. An interval crossing
   zero alone is not evidence of equivalence.
3. If the three cannot be distinguished, this is unresolved evidence. First
   test privileged annotated evidence on a clearly old-evidence-dependent
   subset with validated locations. If even that yields no useful gain, pause
   this memory route rather than spend the next budget on a deeper module.

No automatic gain threshold selects an architecture. The private comparison
table is evidence for inspection, not a proof that any changed answer identifies
one causally lost frame. A future selected model still needs an independent
frozen transfer evaluation and a defensible novelty comparison.

All files here are source-only preparation. No local tests, project/model
imports, GPU work, media processing or remote execution were performed by the
authors; the parent operator performs and records actual A100 validation.
