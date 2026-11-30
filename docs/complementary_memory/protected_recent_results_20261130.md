# Completed training-only protected-recent utility pilot

The frozen-backbone feature phase completed all 160 videos / 800 QAs on four A100s in **54min25s**; all four workers exited zero. A fixed source-weighted ridge gate was then fitted on 128 training videos / 640 QAs and evaluated on 32 source-separated validation videos / 160 QAs. No backbone weights or validation-driven hyperparameters were updated.

## Source holdout result

The metric is equal-video mean of mean-question answer-token cross entropy (CE), including the supplied EOS. Lower is better. This is native free-text QA loss, not benchmark accuracy.

| Fixed or selected branch | Validation CE |
|---|---:|
| Dense recent2 | 2.547124 |
| Carried pooled Reservoir8+32 | 2.431300 |
| Frozen learned utility gate | **2.409899** |
| Lower-entropy branch heuristic | 2.470597 |
| Answer-aware CE oracle | 2.338383 |

The gate-minus-recent difference is **−0.137225**, 95% cluster interval **[−0.205802, −0.076528]**. The always-history arm also improves over recent: −0.115824 [−0.203649, −0.025617].

The additional gate-minus-history difference is **−0.021401 [−0.078223, +0.023051]** and remains uncertain. This pilot supports using history on this native QA source holdout; it does not yet establish that the learned gate exceeds the stronger fixed history baseline.

The gate chooses history on 98/160 validation questions (61.25%). History has lower gold CE on 113 questions and recent has lower CE on 47. Of the 98 historical choices, 78 agree with that gold-CE preference and 20 do not. These are branch-loss preferences, not answer correctness or certified historical-evidence necessity. A CE gate can trade different utility magnitudes; choice-sign agreement alone is not its CE objective.

The answer-aware oracle improves over the observed stronger fixed history arm by −0.092917 [−0.147970, −0.046236]. This is an exploratory upper bound with the fixed comparator chosen from observed validation means, not an achieved routing result.

## Integrity and limitations

Independent A100 CPU verification imports no project modules and runs no model forwards. It checks frozen code/model/data hashes, all 160 media and metadata files, all 160 feature receipts and 800 QA identities, source/group/byte separation and causal frame schedules. It independently reconstructs training-only normalization and ridge coefficients through augmented weighted SVD least squares, and the bootstrap through cluster multiplicity matrix products. All **163,984 numeric entries** agree within **2.23e−15**. This verifies stored-feature lineage and computation; it does not regenerate model features/losses or certify visual grounding.

The 32-video validation set is a heldout part of the native TRAIN pool; the 128/32 selection was metadata-only and source-atomic. Native endpoint QA has unverified historical evidence and visual-memory necessity. The backbone is frozen Original4B. Features depend on the question, so the method is a query-time gate, not a question-blind writer. Independent branches have different compute/visual budgets. The exact recent fallback applies when history is disabled and does not guarantee no harm from selecting history.

The explicitly documented v2 engineering amendment remains part of the protocol: initial BF16 full-vocabulary maximum-logit parity failed before full extraction, while exact packing and repeated dense generation held. V2 uses the existing native training answer-CE check and records the full logit discrepancy; this is not long-stream numerical-equivalence proof.

- Input: `b6899638963d436365417a071311fcc843b4b37d9a9f59d9505636914db6d3c9`.
- Raw report SHA256: `6f67181b15eb300632d75bdf357f7a658fd4a959c647f8f2edb4599c1b3c5249`.
- Gate SHA256: `5f787c4593b95e2162d02268651476ddf24ec458611766a6569b668d183f4bbd`.
- Run: `/data/yyy/tracevl-runs/protected-recent-utility-20261130-001`.

## Fixed public-task transfer test

Freeze this gate, its TRAIN feature normalization, projection and 0.05 threshold before evaluating the previously reused 674-question OVO development subset. Regenerate both Original4B branches and require exact old raw-generation and decoded-RGB reproduction on every source/question. Report gate-minus-dense-recent backward and realtime task macros together, including 97.5% pointwise intervals for the two category comparisons, and strict scoring. Always-history and entropy controls are co-reported. OVO labels do not fit the gate.

TRAIN used constant memory seed17; this transfer preserves the prior OVO source-hashed seed17 rule to keep its existing baseline fixed. Native free-text prompts and official OVO MC prompts also differ. Neither the transfer nor a public accuracy gain is established by this training-only pilot.

[Frozen gate](results/protected_recent_gate_20261130.json) · [Scores](results/protected_recent_development_20261130.json) · [Independent audit](results/protected_recent_verification_20261130.json) · [Fixed pilot protocol](protected_recent_utility_20261130.md)

The fixed OVO transfer subsequently completed and failed: the learned gate chose history on all674 questions and reduced realtime accuracy. [Complete transfer result and diagnosis](ovo_protected_gate_results_20261130.md).
