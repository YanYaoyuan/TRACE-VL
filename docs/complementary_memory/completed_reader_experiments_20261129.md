# Completed role intervention and timed-supervision pilot

Both experiments completed on 29 November 2026 (Asia/Shanghai). All eight evaluation workers exited successfully; all four A100s were idle after completion. Independent CPU verification reproduced all 690 numeric comparisons with zero difference from 9,240 saved option-logit vectors. These are development diagnostics, not official benchmark results.

Neither experiment establishes a new historical-memory improvement. Preserve the checkpoints and complete results; do not automatically expand either recipe.

## Full-regime ingestion/query intervention

The old checkpoint was trained on 64 sources; the new checkpoint continued on 1,024 additional sources. Two freshly encoded cross-role cells supplement the original two diagonal evaluations. Exact full-source dual/single parity checks passed before diagonal reuse. Each cell covers all 77 sources, 385 questions, five delays and four read policies.

| Ingestion weights | Query weights | Reservoir correct at 300 s | Reservoir NLL |
|---|---|---:|---:|
| Old | Old | 56/77 (72.73%) | 0.684881 |
| New | New | 55/77 (71.43%) | 0.693161 |
| Old | New | 57/77 (74.03%) | 0.691295 |
| New | Old | 56/77 (72.73%) | 0.688984 |

The declared primary switches ingestion from new to old while holding the new query checkpoint fixed. Its NLL difference is **−0.001866**, 95% exact-byte-cluster interval **[−0.009541,+0.006201]**. It gains two correct answers with no losses: +2.60 percentage points, but exact paired p=0.50. This is a small observed improvement without reliable evidence of a population gain.

The reciprocal ingestion switch with the old query checkpoint gives NLL **+0.004103 [−0.002906,+0.011240]**, with unchanged correctness. At 180 s the old query checkpoint scores 58/77 with either ingestion checkpoint; the new query checkpoint scores 53/77 with either. Therefore ingestion swapping does not repair the original 180 s correctness regression. This directs the next investigation toward reader behavior and supervision, while untrained cross-role interfaces and coadaptation prevent a causal exclusion of ingestion effects. Text-only outputs follow query weights exactly, as expected.

The full inference phase lasted **2 h 25 min 21 s** while sharing GPUs with training. This is an observed concurrent-run duration, not standalone throughput.

## Matched historical-supervision training

The new arm uses exactly the same first 128 source groups, initial 64-source adapter and Adam64 moments, source order, four ranks, 32 updates and shared ingestion/query architecture as the native128 control. It retains all 635 native QAs and adds 181 weak time-indexed activity-caption QAs, for 816 total; 88 sources have historical auxiliary supervision. It ends at Adam96. An independent native first-update replay reproduces parameters, Adam and RNG exactly.

Adding QAs changes answer-token compute and native/auxiliary weighting despite matching source prefixes and optimizer updates. Auxiliary captions have valid causal intervals but are not certified visual grounding or memory-necessary questions. This experiment does not implement the proposed learned utility writer.

| 300 s read policy | Native correct | Mixed correct | Native NLL | Mixed NLL |
|---|---:|---:|---:|---:|
| Reservoir17 | 55/77 | 55/77 | 0.678257 | 0.683650 |
| Window40 | 51/77 | 50/77 | 0.772124 | 0.777626 |
| Recent replay8 | 47/77 | 47/77 | 0.906342 | 0.913776 |
| Text-only | 44/77 | 45/77 | 0.968838 | 0.973522 |

The fixed primary is mixed minus native300 s Reservoir NLL: **+0.005393**, 95% interval **[+0.000154,+0.010506]**; lower is better. Thus there is no primary benefit and a small worsening at the declared 95% level. The 97.5% interval crosses zero, **[−0.000621,+0.011281]**, so the evidence should not be overstated. The same 55 questions are correct in both arms; a zero-width empirical accuracy interval does not establish population equivalence.

Text-adjusted Reservoir NLL changes by **+0.000709 [−0.006440,+0.008107]**. Consequently the unadjusted NLL result does not establish specific damage to historical visual memory; broader reader/calibration changes can explain much of it.

| Reservoir delay | Native correct | Mixed correct |
|---|---:|---:|
| 0 s | 59/77 | 60/77 |
| 15 s | 59/77 | 59/77 |
| 60 s | 56/77 | 56/77 |
| 180 s | 58/77 | 57/77 |
| 300 s | 55/77 | 55/77 |

Mixed training, including its first-update/restore phase, took approximately **58 min 12 s**; evaluation took **1 h 14 min 05 s**. Peak allocated training memory was **10.57 GiB/rank**. These were concurrent runs and are not fair isolated speed comparisons with earlier experiments.

## Verification and provenance

The independent verifier imports no project scorer and performs no model forwards. It checks 2,772 receipt hashes, 462 source receipts, 2,310 question records and 9,240 prediction vectors across all six cells. It binds candidate scores to the actual mixed training run, checkpoint, tensors, source schedule and Adam state. It also verifies exact native first-update reproduction and every reported mean, 95% interval and 97.5% interval. All 690 checks agree exactly.

- Role input: `a8c25cb9b120978ce428420d06540894ef2ff90b4ea91447dff79b0e93313a09`.
- Role report SHA256: `5a80bbcb12ce3a8bef7cb35bccd0e79414ae4c38a038c8ea6c0400d4aae19644`.
- Supervision evaluation input: `117cfdc76c42393a4d8679f4695ee88f1a12e5d404c4f43396aaf7424cea8bc3`.
- Supervision report SHA256: `ad595fbfb90ca8d09b71b6d54b345af502ec766fa6d93515e49baeef0813ec0b`.
- Actual mixed training run: `45cf97a1cb3b99f1f52b22c2152805caff25ed95bc5e90ca439ad45be9ba46e1`.
- Candidate adapter tensor digest: `447158826359ff674bc88e3e7189845f870a7ac766e5090b28f13a6489ebda23`.

The evaluation manifest inherits legacy native-training fields. Those fields are baseline context, not candidate training history; the actual `mixed/run.json`, `training_config` and scored checkpoint are authoritative. No raw questions or option text are published.

All intervals use the predeclared source-weighted estimator, 73 exact-video-byte clusters, 10,000 draws and seed7. The reused 77-source cohort supplies target times, has one training seed and does not demonstrate unrestricted event retrieval or broad generalization.

## Decision

Close these two recipes as completed diagnostics. Retain the original Reservoir/history benefit and the native trained control as baselines. The next work is to implement pinned public-benchmark adapters and measure fixed baselines on permitted development data, alongside a bounded causal utility-label/ranking probe before training a new writer. Do not substitute additional weak-caption scale for evidence that the actual memory mechanism works. Official final data must remain outside repeated method selection.

[Complete statistics](results/completed_reader_experiments_20261129.json) · [Independent verification](results/completed_reader_verification_20261129.json) · [Fixed supervision protocol](timed_activity_pilot_protocol.md)
