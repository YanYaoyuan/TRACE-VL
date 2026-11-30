# Causal generative OVO development baselines

This experiment produces a common-protocol public-task baseline table for original Qwen3.5-4B, Plain LoRA2500 and the fixed64-source Reservoir reader. It uses the pre-existing filtered OVO development population:674 questions,260 videos and all nine multiple-choice tasks. It is not full official OVO, excludes FAR, and does not reproduce a published native-model leaderboard protocol.

## Fixed systems and observations

All three weight configurations share the same causal two-Hz video observations,65,536-pixel frame budget, official upstream MC prompt and raw full-vocabulary greedy generation with at most16 new tokens. Thinking is disabled. EOS IDs come from the model generation configuration. Sampling, logit processors and constrained-letter decoding are disabled. The comparison therefore declares its own generation settings rather than claiming exact equivalence with every HF `generate` default.

The main streaming interface pools each two-frame block to4×4 spatial tokens. A question-blind live stream retains8 recent blocks plus32 uniformly sampled older blocks, while recurrent/conv state is carried continuously. The seed is fixed at17 with the existing source-keyed seed derivation. At every question the experiment also evaluates:

- `recent8`: a fresh state over the last8 pooled blocks.
- `native_recent2`: a fresh state over the last2 dense blocks, corresponding to the last4 sampled frames, with no spatial pooling.
- `text_only`: the official question prompt with no visual input.

These controls have different frame/token/state budgets, which are recorded explicitly. The original4B arm also uses the declared pooled-stream interface; its score must not be presented as an unrestricted native Qwen baseline. The dense four-frame control helps identify losses from spatial compression. It is not a claimed reproduction of another paper's full setup.

## Causality and compatibility checks

Only complete sampled frame pairs whose actual presentation timestamps do not exceed the question cutoff enter an answer. A query before the next pair's end is answered before that pair is encoded. Queries below four seconds are retained when they have a complete causal pair; unavailable observations fail preparation rather than silently shrinking the cohort.

The official prompt is passed through the native free-text packing branch so that the internal MC prompt is not appended. All question prompt heads must match. Questions and generated answers use disposable cache forks. Every question checks cloned KV values, recurrent state, positions, ownership and retention RNG against the live stream afterward.

Each evaluated source checks native embedding/position packing exactly and cached-versus-uncached full-vocabulary first-token logits with a fixed0.5 maximum absolute gap, plus an argmax/margin check. Four source cases, fixed from stream-length quantiles before scoring, form the GPU smoke. That smoke additionally requires cached and uncached full greedy token sequences to match and repeated queries to be deterministic. CPU tests include a tiny float32 hybrid model, EOS/budget cases and unchanged subsequent ingestion after query forks and KV eviction.

## Data and provenance

Manifest SHA256: `5f196abfa6f1515f16924f96ce63434fca98009886bce63e25b60099a5ac6c54`.

Existing development IDs are checked against the pinned upstream annotation. Final records are not used for selection, inference or reporting. Original diagnostic-half ownership is rechecked. Compared adapters' actual training manifests, selected source IDs and recorded media hashes are used for known-alias/exact-byte overlap checks. These checks do not certify unknown pretraining or perceptual source independence.

Videos are staged from the existing NAS files to `/data`, fingerprinted against the original preparation, then reused by all three models. Full PTS metadata, sampled indices/times, checkpoint receipts, model identity, package source hashes, runtime versions and operational scripts are bound before GPU evaluation. Source RGB lineages must match across weight configurations.

## Execution and reporting

A100 run root: `/data/yyy/tracevl-runs/ovo-native-baselines-20261130-001`.

The controller runs A100 CPU checks, waits for complete data preparation, runs the fixed smoke on four GPUs and automatically starts full evaluation after technical checks pass. Smoke reports timing/integrity only; there is no partial-accuracy gate. Four shards are balanced by total stream steps. Each GPU worker evaluates its assigned sources under all three weight configurations, releasing each model before loading the next. The full inference ceiling is12hours, with a15-hour outer controller ceiling; these are bounds, not runtime predictions. Estimate elapsed time from measured smoke rather than the deadline.

Reports require all674 predictions per model under all four read controls. They retain upstream substring scoring and strict single-letter scoring side by side, with task and category macros. Null/ambiguous responses remain in the denominator. Paired development comparisons use10,000 bootstrap draws,seed7 and exact-video-byte clusters; they are exploratory. MC-only two-category means cannot be labelled the three-category OVO overall.

An initial CPU attempt stopped at an import-wrapping Ruff error before GPU use. Its source/logs/receipts are preserved under `runtime-attempt-001`; the formatting-only repair passed targeted CPU tests and Ruff. Dataset preparation continued unchanged. Original failed training recipes remain closed; this run performs inference only.

Latest verified execution: all260 videos (20,189,068,342 bytes) staged on `/data`; data preparation completed in18min25s. All43 targeted CPU tests plus3 reducer tests passed on A100, with targeted Ruff passing. Four actual GPU smoke workers are running under input `ff96b870b056bd449e8a6aec724cf7ebd6849932ed892db4a2cc49be3d70089b`. Data identity: `8161c4e62d5dfddd4b661198b971e0db06396e526b00a5e462db4c5ec5e47105`;59,293 stream steps per weight configuration, balanced as14,821/14,826/14,825/14,821 across the four shards. No partial quality result has been used to select a configuration.

Full evaluation started at **2026-11-30 09:21:16 CST** after all12 smoke model/source cells and7 questions per model passed. Each smoke source checks exact packing, bounded full-vocabulary logit difference and identical cached/uncached greedy token sequences. Smoke peak allocated memory was8.89GiB (original) and8.92GiB (adapters). The step-weighted full-run estimate is3.09hours; use approximately3–4hours for planning, subject to query density and startup effects. All four full workers are active. These are technical/cost observations, with no partial quality summary.
