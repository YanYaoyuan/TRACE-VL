# Restricted history channels: prospective protocol

8 December 2026. Updated by the owner’s latest instruction: directly train the restricted-QA-FA pair and inspect effects at midpoints. The512-dev frozen-checkpoint pass is no longer a prerequisite. Existing r32 evaluation is complete; its source, checkpoints and results remain immutable. The supplied `trace_vl_streaming_vlm_ideas.md` motivates this experiment; its explanation of the bottleneck is a hypothesis, not an established result.

## Hypothesis and scope

When QA tokens can read historical Full-Attention keys directly, the additional Protected E/Q readout may provide little incremental value. Restricting that direct channel may expose a useful difference between Protected and the matched Capacity control.

This does **not** make E the only history channel. Qwen3.5's other native GDN states S retain history, and recent-token representations can already contain information from earlier frames. A QA-only mask tests direct attention access after a history-bearing prefill. It neither creates persistent streaming nor establishes constant memory.

The first implementation is a removable main-source module, configured by a Git commit and a small experiment config. It must not introduce another complete copy of `src/trace_vl` under `research_proposals/`.

## Freeze inputs before scoring

- Bind the completed paired r32 final checkpoints by actual path and SHA; do not choose an intermediate checkpoint using QA scores. Record each arm's trained arithmetic policy.
- Reuse the qualified 16,384-question TRAIN and source-disjoint 512-question dev manifests, original observations, frame selection and current-runtime frozen visual-feature generation. Do not rescan NAS or reconstruct old evidence annotations.
- Use a fixed small TRAIN fixture for engineering checks, selected by existing metadata to cover differing prefix lengths, right padding and more than two visual blocks. Its losses are engineering outputs, not dev results.
- Freeze dev IDs, option-normalized gold-choice NLL from the first-answer full-vocabulary logits, deterministic generation settings, mask policy, batch layout, seeds and analysis code before the first dev pass. Validate distinct option-token IDs; retain answer-plus-EOS NLL as a secondary measure. No OVO examples or scores enter this choice.
- History-dependent/current-perception strata must use reliable existing annotation or evidence times, fixed before scoring. Temporal/general family labels are only proxies. If evidence metadata is absent, report the dependence stratum as unknown rather than deriving it from correctness changes.

## Four primary cells

Use each checkpoint under both attention policies, retaining exactly the same sampled frames, prefix embeddings, native MRoPE coordinates, QA text and labels.

| Readout | Full historical FA access | QA queries cannot read old visual-token FA keys |
|---|---|---|
| Capacity | C-full | C-blocked |
| Protected | P-full | P-blocked |

The implemented primary restriction physically removes the old visual keys from all eight Full-Attention layers (3/7/11/15/19/23/27/31) immediately after visual prefill and before any question token. Both full and restricted controls use the same split at the final vision_end, preserving the visual-prefill computation. This restricts subsequent QA reads only. The v1 old-history key set contains visual-token positions from completed blocks older than the most recent two, derived from the actual post-pooling span map. Keep timestamps, vision wrappers, global conversation scaffolding, the two recent dense blocks, and valid question/answer-prefix keys. Name this policy `DropOldVisualFA`; retained timestamp/wrapper keys still grow with history. Complete old-block removal requires a separately declared span policy and is not silently substituted for v1. Preserve the causal mask and per-sample padding mask; never permit future keys or another sample's keys. Teacher forcing must not open a path to later answer tokens.

Record the same prefill chunking for both controls; compare cross-chunk BF16 drift descriptively rather than silently equating this with the old unsplit generator. A dense same-shape mask may be added as a separately declared equivalence reference. Log pruned positions and counts locally, not raw QA in cloud monitoring. When no historical visual positions are selected, both new controls must reproduce exactly the same function. Prefix/MRoPE identity, causal/padding behavior, sample isolation and actual QA gradients are finite engineering gates.

Two fixed recent-only replay references, one per checkpoint, may be registered with this pass. They replay only the same two recent dense blocks from a fresh state. They distinguish useful old-history access from merely making one control weaker. Do not add further arms after inspecting the four-cell results.

## Primary analysis and decisions

Primary outcome is per-question option-normalized gold-choice NLL; co-report raw QA accuracy, format validity and current-perception/history strata. Average within video/source first, then compute paired source-cluster bootstrap intervals using the same resamples across all cells. Multiple questions from one video are not independent trials.

For a higher-is-better score `s` (use `-NLL` for the primary outcome), report:

- Full-access effect: `P-full − C-full`.
- Restricted-access effect: `P-blocked − C-blocked`.
- Interaction: `(P-blocked − C-blocked) − (P-full − C-full)`.
- Absolute restriction cost for each readout and comparison with its recent-only reference.

A larger Protected-minus-Capacity gap caused only by collapsing Capacity is not a useful model improvement. Require absolute retained utility and co-report perception costs. The prospective working non-inferiority margin for current-perception accuracy is 2 percentage points; any revision must precede scoring. Report uncertainty instead of interpreting a small positive point estimate as success.

The owner has explicitly moved the development comparisons into the training schedule. Two actual TRAIN updates check autograd, finite optimization and checkpoint recovery, without reading dev quality. They count toward the formal1,024-update budget. Then train both arms in paired256-update blocks; evaluate a fixed128-dev subset at256/512/768 and full512-dev at final1,024. Public OVO uses the final checkpoints only. This replaces the earlier requirement to finish a frozen512-dev screening pass before training.

Both arms use the same originalgrid256/r32+MLP common initialization, zero gates, optimizer/schedule/data order, restricted policy and resource budget. Existing compatible split arithmetic stays in this round; native-PEFT migration is a separate declared change. Default final update remains1,024. Midpoint metrics are observations, not automatic selection of a best public checkpoint. Engineering OOM/nonfinite/integrity failures require repair; a relative gap alone does not establish model usefulness.

## Masking, eviction and the eventual model

A dense QA attention mask still allocates historical K/V and may still compute the complete visual prefill. Report it as masking, not memory savings. A separate physical-eviction implementation must preserve original MRoPE and absolute logical positions, evict the same historical keys at every FA layer, and reproduce the corresponding masked computation within a declared numerical policy. Split prefill at the actual post-pooling final `vision_end` boundary and evict **before any question token**; pruning only after the current question-bearing prefill leaves the shortcut open. Protected `token_offset` tracks absolute consumed tokens, not the pruned cache length. Start every condition from a fresh cache/prefill: the existing generic cache fork does not independently clone the private Protected-state slot dictionary.

A genuinely bounded streaming model additionally needs windowing **during visual ingestion**, bounded text/cache buffers, continuously carried GDN states and disposable question forks. Recent K/V must be formed under that same streaming policy; deleting keys only after an unrestricted prefill is a different intervention. Test increasingly long streams and record actual FA K/V bytes, GDN state bytes, auxiliary buffers, peak allocator/device memory, throughput and P50/P95 latency. Training activations/BPTT are accounted separately. Fixed-size E/S matrices alone do not establish bounded end-to-end memory.

The directly authorized run now jointly trains **restricted-QA-FA Capacity and restricted-QA-FA Protected** from the same declared parent, with matched r32+MLP trainable scope, QA exposures, global batch, update budget and history-window curriculum. Include QA after relevant evidence has left the recent window. Keep the answer branch's state separate from the live video state and declare truncated-gradient boundaries if used. Freeze the resulting configuration before full dev and public evaluation; OVO remains development-exposed, and independent StreamingBench transfer is required before broad streaming claims.

## Removing the split-GEMM compatibility path

The current 104-projection split path preserves historical rank8 arithmetic while training additional rank directions. Removing it changes floating-point execution even when the algebraic LoRA update is unchanged. Therefore:

1. Keep the compatibility loader and source pins for the current checkpoints and their ongoing official evaluation.
2. Keep the same compatibility arithmetic in the directly authorized restricted-QA run. Migrate to native PEFT rank32 only as a separate declared change with fixed common initialization and measured numerical comparison, not as an exact resume.
3. Keep future controls on the same arithmetic path. Consolidate reusable implementation into main source and archive runs by Git commit, config and receipts. Preserve old experiment snapshots as provenance rather than editing them in place.

## Executed engineering admission

Commit `4460c2b` passed12 CPU tests on the A100 host (0.094s; CUDA disabled), followed by commit `e1e5ee2` actual TRAIN-only checks on both completed r32 checkpoints. Both arms passed fresh-cache A/B/A all-vocabulary replay, no-history full/drop exactness, finite synthetic-target teacher NLL and unchanged parameter versions. These do not measure QA quality. On the128-frame TRAIN fixture, pre-question FA KV length changed1,640→648 (992 old visual entries removed at every FA layer); bytes changed53,739,520→21,233,664. Full visual prefill and historical text remain, so this is not a60.5% reduction in total or peak model memory. Receipt: `engineering/history-channel-smoke-20261208-001/smoke-ok.json` under the current r32 run. No new long training was started.
