# Matched historical-supervision pilot — protocol

**Status at declaration: prepared.** The resource schedule was revised before any GPU stage: allow bounded-memory concurrency with the owned role evaluation. Learning, sources and evaluation comparisons remain fixed. This is a reader-supervision experiment, not a test of the proposed learned utility writer.

## Fixed comparison

Use the same first128 source groups from the unchanged full1,024-source schedule as the completed native shared-ingestion control. Keep the same64-source adapter and Adam64 moments, four ranks,32 four-source updates, learning rate1e-5, clipping1, seed17 and recent8+Reservoir32 budget. Use shared ingestion/query weights; the frozen two-model architecture is not expanded.

The existing native128 control has635 native QAs and ends at Adam96. The new arm retains those exact native QAs and adds only the qualified timed-activity auxiliary rows for those same source groups. Compute the auxiliary count and source coverage from training metadata before launch. At least64 of128 groups must have a historical auxiliary row; otherwise hold this pilot for a data revision. This is a supervision-coverage requirement, not a statistical-power or accuracy threshold.

The source objective remains the mean of per-question answer-token CE within each source. Thus adding QAs changes the relative native/auxiliary weighting and total answer tokens; equal optimizer updates and source prefixes do not imply equal token or compute budgets. Record these differences. The original full source order is preserved even for groups without an auxiliary question.

## Validity checks before full training

1. Verify data/code/checkpoint hashes and source/QA identity. Inspect a fixed training-only caption/frame sample, retaining disagreements and weak provenance; do not relabel it as human-certified grounding.
2. On A100, reproduce one original native-control four-source update through the new entry point, comparing query tensors, Adam state and RNG against the saved native control. No altered weight/cache identity is allowed to pass as reproduction.
3. Validate one mixed-supervision update and checkpoint restore, finite answer CE/LoRA gradients, unchanged frozen parameters and state-fork isolation. Check native8-step packing parity with the actual free-text question path. No full-prefix-gradient claim.
4. Permit concurrency with the known owned role evaluation only when all four selected GPUs have at least19GiB free in three snapshots. Bound each new training process's allocator to0.375 of its device (approximately15GiB). The previous measured two-backbone evaluation footprint is below19GiB/device and the existing single-backbone training allocation below12GiB; retain real first-update resource checks. Do not stop unrelated jobs. A launcher must remain bounded, identify its own children and hold on failures. Co-running times are not standalone throughput or a fair speed comparison with the earlier isolated control.

## Complete evaluation

Use the same complete77-source/385-query development cohort, all five delays and four read controls. The primary is300s Reservoir option-normalized gold NLL, mixed-supervision reader minus the completed matched native128 reader; lower is better. Preserve the source-weighted estimator and73 exact-byte bootstrap clusters,10,000 draws,seed7 and95% interval. Accuracy, other delays, text adjustment and read controls are secondary. No partial-quality or best-delay selection.

The cohort is reused and gives the target time in the question. Results do not establish unseen event retrieval, official benchmark performance, a learned writer, or novelty of auxiliary caption training. A positive direction informs the next matched memory-method test and independent evaluation. An inconclusive/negative result motivates a documented model/data revision rather than an automatic larger repeat of the same recipe. Preserve all artifacts and report the complete result.
