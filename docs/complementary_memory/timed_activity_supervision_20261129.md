# Timed activity auxiliary supervision

**29 November 2026 — data prepared, model efficacy not evaluated.** Development and manuscript work now proceed independently of other developers. The goal is a trained video-understanding method with public evaluation, not indefinite mechanism diagnostics.

## What the prepared data contains

The existing1,024-source FineVideo training population is unchanged. Its5,082 native endpoint QAs are preserved byte-for-byte. The reviewed v2 training-only transform adds **1,395 weak activity-caption QAs**, producing6,477 mixed examples.690 sources have auxiliary questions;663 have a historical auxiliary question. All1,024 sources remain in the native control and mixed manifest.

|Evidence age at the actual endpoint|Auxiliary QAs|
|---|---:|
|0–8s|139|
|60–180s|315|
|180–300s|338|
|At least300s|603|

Each question explicitly names an annotation interval and asks for its visible activity. It supplies a temporal retrieval target. This auxiliary training objective must not be described as successful natural-language event retrieval, verified grounding, or memory-dependent benchmark construction. Answers are the provider's weak activity captions. No development/final questions, predictions, or correctness values affect selection.

Candidate filters retain2–30s activity intervals and5–400 character captions, excluding declared audio/meta/uncertainty word cues. At most one candidate per age bin/source is selected by a fixed hash. These lexical rules do not verify that a caption is visually supported. Every accepted question has at least one complete actual2fps sampled two-frame block within its evidence interval and an answer budget of at most512 tokens including EOS.

A fixed eight-source visual inspection of the first candidate version found four broadly supported activities, three partial/mixed cases and one speech-specific description unsupported by frames alone. We expanded speech-content exclusions before training and rebuilt v2, reducing the auxiliary total from1,431 to1,395. This was training-side data review, not selection using development predictions. The small inspection does not certify the resulting corpus; weak-grounding flags remain false. [Inspection receipt](results/timed_activity_visual_review_20261129.json).

The strict timestamp audit accepts11,935 activity and11,965 prop intervals;4,346 malformed/out-of-video intervals are recorded separately.905 sources have an activity interval ending at least300s before the video endpoint, before caption/length/duration filtering. An initial audit allowed1ms endpoint tolerance; the downstream strict validator caught one activity and one prop outside the true endpoint. They were excluded in a new audit, with no interval clipping or boundary relaxation. Earlier reports and failed attempts are retained.

## Training integration and checks

`timed_supervision.build_activity_aux` derives candidates and retains weak-label provenance. `mixed_training_sources` is a distinct validation profile; the original native-only parser still rejects evidence-labelled rows. `train_endpoint_scale --supervision-profile timed_activity_aux` checks the qualified mixed receipt, exact original native-control prefix, media identities and matching source order. Ingestion remains question-blind and detached. The auxiliary changes answer supervision; it does not add backpropagation through the complete prefix or implement a learned writer.

A100 CPU verification: **658 tests passed,3 skipped**, and full source/test/script Ruff passed. Coverage includes source-order equality to the original native parser, unchanged native records, future-interval refusal, provenance, sampled-evidence declaration, deterministic construction and speech-content regression cases. The real1,024-source materialization, actual PTS coverage and tokenizer budget checks completed. No tests, lint or model execution ran on the authoring computer.

Data root: `/data/yyy/tracevl-runs/timed-activity-aux-20261129-005/data`.

- Mixed manifest SHA256: `786ff307826b67b1a447c128150cb2d2b64105dff349f01f69b79257cdc6bef3`.
- Unchanged native SHA256: `4429de41c80f3f6579b9af34983db03300d73aab9395d3d1107473355027cddc`.
- Auxiliary SHA256: `dbad326287f6e230203499ac26e5c988abb947c6194570e98ee39faaf16e21f7`.
- Strict annotation SHA256: `c05bce8ae8f3129c641e3ab66b2678b06e834f614efb25abca9e9d01d5a0ea4a`.

[Strict audit](results/timed_supervision_strict_audit_20261129.json) · [Prepared data report](results/timed_activity_aux_preparation_20261129.json).

The bounded matched supervision pilot uses635 unchanged native QAs plus181 auxiliary QAs on the same first128 groups;88 groups have a historical auxiliary. It first reproduces the original native update, then trains and evaluates the new reader. Neither data preparation nor passing tests is a model improvement. The main paper still requires an actual memory-method comparison, current-perception checks and official benchmark results.

**Launch update:** the concurrent run is `/data/yyy/tracevl-runs/timed-supervision-pilot-20261129-002`. Its native four-source reproduction completed with exact parameters, Adam and RNG equality to the original control; the mixed-supervision first update is now running. Training is allocator-bounded to0.375/device and co-runs with the owned role evaluation. After validity checks it resumes to32 updates and automatically evaluates all77 development sources/385 queries. This launch is not a quality result. [Native reproduction proof](results/timed_activity_native_reproduction_20261129.json).
