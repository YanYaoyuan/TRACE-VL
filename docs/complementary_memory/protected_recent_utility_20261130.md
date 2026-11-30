# Protected recent perception with separately enabled history

The matched-frame control identifies a realtime cost of the current 4×4 pooling intervention: 70.04% dense versus 61.94% pooled under frozen Original4B. The next candidate therefore preserves the strongest measured dense recent-frame path and tests whether independently maintained history is useful for a given question.

This pilot implements a **query-time branch utility gate**, not a question-blind memory writer. No model improvement is claimed before its held-out results. Original4B remains frozen, with no LoRA continuation or optimizer updates to its language/vision weights.

## Candidate and exact fallback

- Recent branch: fresh native replay of the last two dense temporal blocks, or four sampled frames.
- History branch: independently carried native state with 4×4 pooled observations, recent8 plus Reservoir32 KV retention, seed17.
- Gate: hard selection of one complete branch, without token mixing or prefix fusion.
- Disabled-history path: return the exact recent generation; never invoke the lazy historical-generation callable. Dropping historical KV from a carried state is insufficient to implement this fallback.

The branches have different observation, state and compute budgets. This is a system candidate, not a matched-compute claim. Even after fitting, selecting history can hurt a question; exact fallback only guarantees behavior when history is disabled.

## Training-only pilot

Reuse the fully staged FineVideo native endpoint TRAIN pool: 1,024 videos / 5,082 QAs, manifest SHA256 `4429de41c80f3f6579b9af34983db03300d73aab9395d3d1107473355027cddc`. Exclude known OVO/anchored/reader development aliases and exact media bytes, then freeze 128 training and 32 validation sources by metadata-only hashes. No question semantics, gold answers, model outcomes or durations select the partition. All QAs from one source remain together; uploader metadata groups and exact-byte clusters cannot cross the split. Unknown reencoded common origins remain uncertified.

These are native full-video free-text questions. Historical evidence intervals and visual-memory necessity are unverified. The source holdout is independent for this gate; no public development answers are gate-training labels.

Each branch supplies 35 gold-free tail-only features: a fixed 32-dimensional normalized projection of its final question-prompt hidden state, next-token full-vocabulary entropy, top1 log probability and top1/top2 log-probability gap. Gold answer CE is measured on a **different disposable fork**, including the supplied EOS and excluding prompt-token loss. The utility target is recent mean answer-token CE minus history mean answer-token CE.

Fit a fixed source-weighted ridge model to clipped training utilities (±5 nats/token), with training-only feature normalization, unpenalized intercept and λ=1. Choose history only when predicted utility exceeds 0.05 nats/token. There is no validation-driven hyperparameter search or checkpoint selection. No backbone parameters change.

## Execution and readout

Run A100 CPU tests and lint, actual media/metadata/model hash qualification, then four fixed source smoke cases. Smoke requires exact native embedding/position packing, cached/uncached mean answer-token CE gap ≤0.05, repeated dense generation equality and an exact lazy disabled-history fallback. It records full-vocabulary logit gaps and argmax agreement separately and emits no aggregate quality scores.

The initial protocol's max-over-vocabulary 0.5-logit gate failed before any full extraction. A bounded first-eight-step diagnostic on the failed source found exact packing, a 0.578125 maximum BF16 logit gap, unchanged argmax and 0.00324249 answer-token CE difference; jointly ingesting the prefix still produced a 0.501953 maximum gap. Protocol v2 explicitly replaces that engineering gate with the existing native reader-training CE tolerance and records the logit discrepancy without claiming it passed. The original inputs/logs are retained; source selection, backbone weights, utility fit and validation rules are unchanged. This amendment does not certify long-stream numerical equivalence.

After smoke, four A100 workers extract frozen features for all 160 sources. Each source is published atomically; source hashes, complete QA IDs, live KV/recurrent state/positions/RNG and unchanged frozen parameters are checked. No partial quality readout or automatic public-benchmark evaluation is scheduled.

Fit only after complete extraction. Report equal-source means of mean-question answer-token CE for always-recent, always-history, the learned gate, an entropy heuristic and an answer-aware CE oracle. The oracle is a gold-aware upper bound. Validation uncertainty uses exact-video-byte clusters, 10,000 draws, seed7. A CE improvement on this 32-source holdout alone is not public accuracy, verified memory necessity or a paper-level method result.

Run root: `/data/yyy/tracevl-runs/protected-recent-utility-20261130-001`. Current launch/status receipts determine whether CPU preparation, smoke, extraction or fitting is active; the experiment is not complete merely because its code has been deployed.

Implementation: `src/trace_vl/core_vlm/protected_recent.py`; isolated worker, preparation, fit and controller scripts are archived under `operational/protected_recent_utility/`.

At launch, all 45 targeted A100 CPU tests and lint passed. All four v2 real-model smoke cases passed exact packing, dense-repeat and lazy fallback checks; the largest short answer-CE difference was 0.0214503. Four extraction workers then started on the full 160-source / 800-QA population. The measured full-phase planning estimate is approximately 75 minutes, not a completion guarantee. Backbone weights remain frozen; gate fitting follows full extraction.
