# Frozen-F input-budget diagnostic: completed 2 December 2026

**The current 4×4 historical compression loses information that the frozen F
reader can use.** At the same 128 sampled frames, retaining native dense
history raised accuracy from **80.167% to 83.833%: +3.667 percentage points,
95% source-cluster interval [1.500, 6.000]**. Gold-answer option-normalized NLL
also improved by **−0.09955 [−0.14327, −0.05716]**. This is a positive,
actionable result for this checkpoint and development population: preserve
more historical visual detail in the next architecture experiment.

All four arms completed the same 600 questions from 300 source clusters before
quality analysis. Evaluation started at 10:59:28 and completed at **11:26:46
China time (UTC+8)**, approximately **27 minutes 18 seconds**. The controller
reports all four complete, a matching final-report hash, no partial quality
read and no automatic training. The executed source commit is
`aa51036b827e2e8eb4287825e5852c64c1fd319a`.

## Four-arm result

The final native F checkpoint and weights are identical in every arm. Within
each frame count, pooled and full-history inputs use exactly the same actual
frames, native features and source coordinates. Grid4 retains the recent two
blocks as native dense features; full mode retains every historical and recent
token without pooling.

| Arm | Actual frames | Historical features | Accuracy | Gold-option NLL | Mean prefix tokens | Mean LM generation time |
|---|---:|---|---:|---:|---:|---:|
| A128_grid4 | 128 | 4×4 pooled | 80.167% | 0.58414 | 1,737.775 | 0.738 s |
| B128_full | 128 | Native dense | 83.833% | 0.48459 | 4,724.315 | 1.305 s |
| C256_grid4 | 256 | 4×4 pooled | 82.000% | 0.56327 | 3,316.355 | 1.118 s |
| D256_full | 256 | Native dense | 82.833% | 0.49205 | 9,385.775 | 2.279 s |

All differences below are left arm minus right arm. Negative NLL differences
favor the left arm; positive accuracy differences favor the left arm. The
preplanned paired source-cluster bootstrap uses 4,000 draws and seed 23.
Intervals are descriptive exploratory 95% intervals, without a
multiple-comparison correction.

| Contrast | Accuracy difference, pp [95% interval] | NLL difference [95% interval] |
|---|---:|---:|
| B128_full − A128_grid4 | +3.667 [1.500, 6.000] | −0.09955 [−0.14327, −0.05716] |
| C256_grid4 − A128_grid4 | +1.833 [0.167, 3.667] | −0.02087 [−0.05894, 0.02095] |
| D256_full − C256_grid4 | +0.833 [−1.500, 3.167] | −0.07122 [−0.11704, −0.02911] |
| D256_full − B128_full | −1.000 [−2.833, 0.833] | +0.00746 [−0.02682, 0.04407] |

The benefit of dense history is supported by NLL at both sampling budgets.
At 256 frames, the accuracy interval still crosses zero. Increasing frames
with grid4 produces a smaller positive accuracy difference, while its NLL
interval crosses zero. With full history, 256 versus 128 frames has no
established benefit in either measure. That uncertainty does not establish
equivalence or show that additional frames are useless.

The predeclared interaction `(D−C)−(B−A)` is −2.833 pp
[−5.500, −0.333] for accuracy and +0.02833 [−0.00772, 0.06420] for NLL.
The observed accuracy effect of dense history is smaller at 256 frames; the
NLL interaction remains uncertain. The two budget changes should not be
assumed to deliver additive gains.

## Cost and interpretation

B128_full uses **2.72× the mean prefix tokens and 1.77× the mean LM generation
time** of A128_grid4. Peak allocated GPU memory is approximately 9.32, 9.98,
10.03 and 11.26 GiB for A, B, C and D respectively. The result establishes
usable information headroom with extra tokens and compute. It does not
establish an architecture gain at a matched budget.

End-to-end means are 2.568, 1.352, 3.769 and 2.383 seconds for A through D.
Those numbers have different cache conditions: A/C each record 300 feature
cache writes and 300 hits; B/D each record 600 hits and zero writes. B's lower
observed end-to-end time therefore cannot be interpreted as faster full-history
processing. LM generation time excludes feature preparation but includes
native prefix packing and decoding; these are stress measurements rather than
a matched-throughput or energy benchmark.

Across 128 and 256 frames, the standard uniform samples are not nested. The
recent four actual frames changed in all 600 questions. The temporal contrast
therefore measures overall sampling-budget sensitivity, including recent-frame
timing, rather than isolated historical coverage.

## Data scope and evidence

The qualified cohort contains 300 distinct media SHA-256 values and 600 native
NExT-QA validation endpoint questions, with no selected row dropped. Selection
was outcome-blind. Source aliases and exact media bytes were excluded against
the documented current-F training lineage, documented mainline development
registry and discovered local run manifests; all four documented source/byte
overlap counters are zero. Media qualification passed before scoring.

**The project-wide NAS legacy-archive exposure audit remains incomplete.** The
receipts explicitly retain `project_wide_exposure_audit_complete=false` and
`project_unknown_legacy_archive_audit_pending=true`. This is documented-lineage-
disjoint exploratory development, with no project-wide untouched, foundation-
pretraining or perceptual-near-duplicate purity claim.

F was trained with grid4 and at most 128 frames. These are frozen-checkpoint
inference-interface comparisons, including inputs outside that training
geometry. They establish no trained new architecture, continuous-state stream
memory or official benchmark score. A null input contrast cannot rule out a
benefit after matched training.

The [anonymous final A100 report](a100-final-report.json) preserves all arm
metrics, contrasts, costs and private artifact hashes. Its original final
report SHA-256 is
`fbe8253d4993a9055cb875b9724bbfaae2a4f4b372547bb22302e3425a5ff6c2`;
the controller records the same hash. A separate A100 stdlib reconstruction
checked all 2,400 saved raw outputs and gold-option losses, all four run and
prediction-file hashes, and identical same-cap observations. It reproduced
481, 503, 492 and 497 correct answers for A through D; B versus A gained
36 questions and lost 14, net +22. See the [integrity receipt](a100-final-integrity.json).
See also the
[data qualification](a100-data-qualification.json),
[real TRAIN geometry admission](a100-train-admission.json),
[prospective scope revision](PROTOCOL_REVISION_20261202.md) and
[frozen runtime protocol](../../research_proposals/f_input_budget_20261202/runtime/protocol.json).
Source IDs, raw QA, media and predictions remain on A100. Only source/document
operations ran on the authoring PC.

## Next architecture experiment

Focus the next candidate on **detail-preserving historical compression**.
Keep a native F control and a small trainable compression module, each trained
with LM LoRA under the same initialization, curriculum, sampled frames and
training budget. Preserve full-token history as an explicit higher-cost
reference, and account for frame, token, memory and runtime differences.
Evaluate whether the trained candidate recovers the observed dense-history
advantage within a controlled compression budget before expanding the method.

This completed diagnostic makes that next experiment concrete. It launches
no new training and provides no automatic frame-budget expansion or arm
promotion rule.
