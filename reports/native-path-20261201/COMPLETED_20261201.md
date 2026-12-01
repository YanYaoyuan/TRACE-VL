# Native historical context has clear NExT-QA value; cross-domain retention remains unresolved

Both matched four-A100 LM-LoRA models completed their fixed final-256 checkpoints. All six evaluations are complete: 1,744 NExT-QA and 674 OVO questions for the common initializer, recent-only R, and native-history F. The original evidence and its identifier-only derivative both passed the unchanged independent numeric verifier. Run: `/data/yyy/tracevl-runs/native-path-20261201-001`.

| Subject | NExT-QA strict / choice | OVO strict / choice | NExT option NLL | OVO option NLL |
| --- | ---: | ---: | ---: | ---: |
| Initial recent | 1,192/1,744 (68.349%) | 402/674 (59.644%) | 0.907096 | 1.006564 |
| R: trained recent | 1,252/1,744 (71.789%) | 375/674 (55.638%) | 0.761972 | 1.067307 |
| F: trained native history | 1,431/1,744 (82.053%) | 382/674 (56.677%) | 0.487956 | 1.117195 |

All 7,254 new generations satisfy the strict MC format. The point scores therefore do not arise from an output-format difference.

## What the matched comparisons establish

F minus R on NExT-QA is **+10.2638 pp**, source-cluster 95% CI **[+8.1286, +12.6329]**. Gold-option NLL(R)-NLL(F) is **+0.274016 [0.224541, 0.324082]**. Additional recent-only training also helps this cohort: R minus the exact-input initializer is +3.4404 pp [1.5481, 5.2574], with NLL gain +0.145124 [0.110936, 0.178535]. Native historical evidence has substantial usable headroom in this setting.

F and R share initialization, QA order, optimizer recipe and LoRA parameter count. F supplies more historical evidence, visual tokens and computation. This is a native-input/model-path comparison, not an isolated temporal-causality intervention or a new-architecture gain. F has no added reader or temporal module. It is pooled historical context, not a full-dense 128-frame arm.

## OVO is a material limitation

R loses 4.0059 pp against its initializer on overall OVO [-6.5529, -1.4305]; NLL also worsens. F minus R is +1.0386 pp [-2.2525, 4.6027], while NLL(R)-NLL(F) is -0.049888 [-0.125135, 0.026044]. Neither trained model beats the initializer's 59.644% overall score.

| OVO task macro | Initial recent | R | F |
| --- | ---: | ---: | ---: |
| Backward recall | 49.755% | 40.275% | 48.656% |
| Realtime perception | 68.320% | 66.183% | 63.204% |

F recovers backward accuracy against R by +8.3816 pp [2.2676, 14.8686], but its backward NLL interval crosses zero and its point accuracy remains below the initializer. Realtime F-R accuracy is -2.9792 pp [-6.6008, 1.0207]; realtime NLL gain is significantly negative, -0.147012 [-0.237961, -0.061697]. The evidence supports a useful native historical path alongside a training/generalization problem; it does not establish broad historical-memory improvement.

The old unary side-reader S is included only after exact observation/current-prompt identity gates. R has lower NLL on both cohorts and higher overall OVO accuracy, but S allocates extra reader parameters. This contextual comparison is not isolated capacity attribution.

## Checkpoints, exposure and scope

Both arms load the same authenticated Plain checkpoint after 128 earlier updates under a 32-frame interface. The initializer above is re-evaluated with R's exact new input, so the old Plain 32 score is not substituted. Each new arm trains 256 updates, global batch 16, seed 17, rank 8 LoRA at 2e-5, answer/EOS CE and fresh optimizer. Each sees 4,096 presentations from 2,418 distinct TRAIN QAs /833 sources, including 1,678 repeats. All selected long-source QAs belong to the temporal mixture family.

F uses up to 62 historical 4x 4 blocks plus the same 2 dense recent blocks as R. The supplied prefix has up to 128 distinct chronological frames. Both train 6,193,152 LoRA parameters; added visual/temporal parameters are zero. Each QA starts fresh LM state. No continuous-source state carry or reservoir eviction is exercised. These are reused development cohorts, one seed, an internal native prompt, and no full official OVO/StreamingBench result.

F final checkpoint: `/data/yyy/tracevl-runs/native-path-20261201-001/train/full/checkpoint-000256`; run `6e8e3dc0c567365a7d73a9ee89339cb6ff620c7a8473ba6dd6aa6720d07a8d0d`; loaded LoRA tensor digest `38a48bf1dfad0f40db0340708f7698fb1aa896aa39f22b43fecfdb55178de19d`.

## Independent reconstruction and execution deviation

The original and anonymous evidence independently reconstruct 579 report numbers,10,069 exact counts,17 booleans and 9,672 raw FP32 NLL values, including 2,418 imported unary-reader outputs. Both pass; maximum report discrepancy is 2.498e-16. The derivative replaces row/source identifiers with fixed-width ordinals while preserving all source orders, stratum membership, predictions and numerical values. Original artifact hashes remain explicitly scoped to the private originals. It exports no identifier lookup or question/option text; retained media hashes and predictions are pseudonymous, not a formal anonymity guarantee. See [audit](independent_numeric_audit_20261201.json), [transformation receipt](anonymization_20261201.json), [verifier](verify_complete.py) and [portable evidence](complete-evidence-anonymous_20261201.json.gz), SHA256 `1b6af4f1e94542cc6a51e50885a3eaa5e7d1fdb3eeb36ed99603660f4c2ad799`.

A parallel, separate backend probe triggered the controller's 30GiB-free GPU guard after the two recent-path NExT evaluations. It was a scheduling error. After the probe exited, an authenticated sidecar reused both final checkpoints and both complete evaluations, then ran exactly the four missing evaluations and the frozen summarizer. All 270 released files, model weights, evaluation settings and training schedule remained unchanged; no model was retrained. During diagnosis the observer incidentally printed the completed R report. This exposure was not used to change checkpoints, method, schedule or decision thresholds; complete paired-effect analysis waited for all six cohorts. Automatic diagnostic log dumping was then disabled.

The BF16 FLA/fused-convolution optimization is **not adopted**: primitive checks passed, but a real 4B comparison failed the original logit/LoRA-gradient criteria. Its faster capture timing is not reported as admitted model throughput. The completed R/F experiment retains its original Torch backend.

## Next controlled model experiment

Keep F as the common trained initializer. Compare continued F, ordinary temporal bias, and a history-partition-preserving temporal bias under the same balanced 4,096-QA curriculum (2,048 general +2,048 temporal). Both added modules have 65,792 parameters and exact zero-coefficient F initialization. All arms use fresh optimizers, identical examples/order/visual budgets, fixed 256 further updates, global 16, LM LR2e-5 and module LR1e-3; answer/EOS CE only. Actual data qualification, real zero-init/cache/gradient/checkpoint admission and frozen-source four-rank flows precede training.

The architecture comparison is against both continued F and the identical-parameter ordinary bias. Any shared curriculum gain belongs to all arms. Local attention conservation does not guarantee end-to-end perception preservation, and novelty is unestablished. Full official protocols and independent training replication remain outstanding. Public-data inventory finds all 644 OVO source videos and StreamingBench archives covering 900 source videos, but media/clip/audio/protocol qualification is separate from these development scores.
