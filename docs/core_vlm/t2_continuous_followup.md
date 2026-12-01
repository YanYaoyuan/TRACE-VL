# Conditional T2 continuous-ingestion follow-up

Planning note, 1 December 2026. **Held after the completed T2 pilot:** P did not establish a benefit. The next scheduled package is the matched native-path R/F model control, not this continuous-ingestion proposal. See [complete results](../../reports/t2-quick-20261130/COMPLETED_20261201.md). Written while the quick comparison was running; no quality scores are established. This is an implementation proposal, not a launch, scaling authorization or result. First finish the [fixed quick comparison](t2_quick_pilot_20261130.md), audit complete P/S/U outputs and decide whether its NLL/accuracy/perception evidence justifies this follow-up.

## Smallest truthful experiment

Reuse the fixed final-256 checkpoints and existing development cohorts for a **new, separately identified inference protocol**. Ingest each complete declared observation chronologically at 2 FPS, then answer its existing questions at their original cutoffs. Preserve full-prefix labels, source IDs and all question IDs. Never replace a whole-video observation with its last 64 seconds. This tests continuous visual ingestion and bounded storage with fresh recent-only LM question prefill; it does **not** test carried Gated DeltaNet state or establish training on continuous streams. The sampling-distribution change from uniform128 must be disclosed.

Freeze one source/query schedule for every arm before inference. At half-second clock slots, select the latest actual PTS available at that slot, preserving decoder order and distinct frame indices. Publish only completed two-frame native blocks after their second frame arrives. Hold sources/cohorts unable to supply the declared distinct-frame cadence; never repeat frames, move a cutoff or invent evidence. Report actual sampling gaps and recent-frame spans.

Keep the newest two completed blocks dense. When a third arrives, the oldest recent block becomes an eligible historical item. Maintain a source-seeded Algorithm-R reservoir of at most 64 old blocks, each represented by its immutable 4×4 region means. Retain original block IDs, actual frame-pair times and midpoint times; apply no learned update to stored values. For reading, order selected old blocks chronologically and append the two pooled recent candidates. Reset state at source/observation boundaries. Questions receive immutable snapshots; answering never updates ingestion state.

## Necessary implementation seams

- **Decoder:** add a forward-only iterator beside [data.py](../../src/trace_vl/core_vlm/data.py), using validated PTS and original decoder indices. Decode sequentially once, rather than launching full-video selection for every question or block. Bound the pending-frame queue; make backpressure explicit.
- **Encoder/writer:** encode each completed pair once with frozen native vision. Add a source-local reservoir state holding 64 pooled blocks plus two dense blocks, RNG state, old-item count and provenance. Match the current [memory_bank](../../src/trace_vl/core_vlm/t2_native.py) source seed and reservoir draw sequence exactly. Never cache trainable projections.
- **Prompt:** call [prepare_native](../../src/trace_vl/core_vlm/native.py) on only the latest four actual frames at question time. Supply original source FPS/count and selected decoder indices, with a recent-frame RGB digest and unchanged cutoff. Preserve processor timestamp tokens, template, options, answer/EOS supervision and native recent-only RoPE. Record whole-stream provenance separately; never construct and then slice a giant full-video `NativeLayout`.
- **Model input:** add an explicit snapshot path to `_pack`/`memory_bank`; do not feed selected reservoir entries back through reservoir selection or pretend they were the complete observation. Reuse `SideMemoryContext`, the two readers and disposable question-generation cache unchanged.
- **Scheduling/cache:** replace full-window `Samples`/`SharedVisionSamples` construction with source ingestion plus snapshot lookup. Give this producer a new identity. Keep model/checkpoint/source-byte hashes, frame schedule, source resets and query events identical across arms. Existing uniform128 features cannot impersonate 2-FPS observations.

## Admission checks and measured cost

Compare streaming snapshots against an offline replay of the **same 2-FPS block tensors**, including overflow beyond 66 blocks: exact selected IDs, values, timestamps and RNG recovery. Check interrupted/resumed ingestion, interleaved sources, odd pending frames, early cutoffs, VFR and half-rounding timestamp displays. Verify unchanged live state after multiple questions. Require matched recent native logits/positions, checkpoint recovery, and streaming/offline QA predictions under the declared numerical execution tolerance.

Current T2 requires four sampled frames; earlier queries hold their frozen cohort unless a separately frozen warm-up rule is added.

Measure a fixed short/long source set first: decoding, preprocessing, encoding, reservoir update, question prefill and generation separately; synchronize GPU timing. Report cold/warm throughput, maximum queue depth, retained tensor bytes and allocated/reserved GPU peaks as duration grows. Include disk/cache growth separately from bounded live state. Derive any ETA from these measurements and actual remaining sources/questions.

Hold on cadence, causality, label-scope, isolation, equivalence or memory-growth failures. An unfavorable completed P/S/U result requires reassessment before this implementation. Positive frozen-checkpoint transfer would motivate a separately reviewed matched training plan, not automatic longer training or a paper claim.
