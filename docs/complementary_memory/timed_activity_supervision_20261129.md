# Timed activity auxiliary supervision

**29 November 2026 — data prepared, model efficacy not evaluated.** Development and manuscript work now proceed independently of other developers. The goal is a trained video-understanding method with public evaluation, not indefinite mechanism diagnostics.

## What the prepared data contains

The existing1,024-source FineVideo training population is unchanged. Its5,082 native endpoint QAs are preserved byte-for-byte. A deterministic training-only transform adds **1,431 weak activity-caption QAs**, producing6,513 mixed examples.705 sources have auxiliary questions;681 have a historical auxiliary question. All1,024 sources remain in the native control and mixed manifest.

|Evidence age at the actual endpoint|Auxiliary QAs|
|---|---:|
|0–8s|144|
|60–180s|322|
|180–300s|346|
|At least300s|619|

Each question explicitly names an annotation interval and asks for its visible activity. It supplies a temporal retrieval target. This auxiliary training objective must not be described as successful natural-language event retrieval, verified grounding, or memory-dependent benchmark construction. Answers are the provider's weak activity captions. No development/final questions, predictions, or correctness values affect selection.

Candidate filters retain2–30s activity intervals and5–400 character captions, excluding declared audio/meta/uncertainty word cues. At most one candidate per age bin/source is selected by a fixed hash. These lexical rules do not verify that a caption is visually supported. Every accepted question has at least one complete actual2fps sampled two-frame block within its evidence interval and an answer budget of at most512 tokens including EOS.

The strict timestamp audit accepts11,935 activity and11,965 prop intervals;4,346 malformed/out-of-video intervals are recorded separately.905 sources have an activity interval ending at least300s before the video endpoint, before caption/length/duration filtering. An initial audit allowed1ms endpoint tolerance; the downstream strict validator caught one activity and one prop outside the true endpoint. They were excluded in a new audit, with no interval clipping or boundary relaxation. Earlier reports and failed attempts are retained.

## Training integration and checks

`timed_supervision.build_activity_aux` derives candidates and retains weak-label provenance. `mixed_training_sources` is a distinct validation profile; the original native-only parser still rejects evidence-labelled rows. `train_endpoint_scale --supervision-profile timed_activity_aux` checks the qualified mixed receipt, exact original native-control prefix, media identities and matching source order. Ingestion remains question-blind and detached. The auxiliary changes answer supervision; it does not add backpropagation through the complete prefix or implement a learned writer.

A100 CPU verification: **23 tests passed**, including source-order equality to the original native parser, unchanged native records, future-interval refusal, provenance, sampled-evidence declaration and deterministic question construction. Targeted Ruff passed. The real1,024-source materialization, actual PTS coverage and tokenizer budget checks completed. No tests, lint or model execution ran on the authoring computer.

Data root: `/data/yyy/tracevl-runs/timed-activity-aux-20261129-003/data`.

- Mixed manifest SHA256: `49821a8ddf1c022a692d5e521e414a6066b3261400c1872ecbb8f054c9122a22`.
- Unchanged native SHA256: `4429de41c80f3f6579b9af34983db03300d73aab9395d3d1107473355027cddc`.
- Auxiliary SHA256: `c468aa2ec23f9cf6bd1b3a7b31e95f885bb68d76edacfeb860b4d789cabfa62d`.
- Strict annotation SHA256: `c05bce8ae8f3129c641e3ab66b2678b06e834f614efb25abca9e9d01d5a0ea4a`.

[Strict audit](results/timed_supervision_strict_audit_20261129.json) · [Prepared data report](results/timed_activity_aux_preparation_20261129.json).

Next: visually inspect a fixed training-only sample and run a bounded matched supervision pilot. Neither data preparation nor passing tests is a model improvement. The main paper still requires an actual memory-method comparison, current-perception checks and official benchmark results.
