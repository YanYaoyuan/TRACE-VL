# T1 matched pilot: completed results, 30 November 2026

The 128-update pilot does **not establish a CCM architecture gain**. T1 answers two more questions correctly than trained Plain and seven fewer than ordinary temporal T0. Both source-cluster paired intervals include zero and have upper bounds below the frozen +2 percentage-point progression target. This conclusion applies to this one-seed, bounded 32-frame development experiment; it does not establish that every longer-trained recurrent-memory model must fail.

## Complete matched comparison

All three arms completed 128 updates and 2,048 distinct QA presentations with the same fresh base, initial LoRA, realized QA schedule, learning rates and input/token budgets. Training population: 39,997 existing TRAIN QAs/20,371 videos; this pilot is not a complete 40K training pass. Observations: 32 sampled chronological frames, 14 historical 4×4 blocks plus 2 dense recent blocks. QA gradients train LoRA and, for T0/T1, their added modules. Each question starts a fresh LM prefill; continuous carried-LM memory is outside this experiment.

The complete frozen NExT-QA development cohort contains 1,744 questions from 200 source videos. Greedy generation is limited to 8 tokens. The trained arms have no malformed outputs, so strict and auxiliary option-score accuracies coincide.

| Trained arm | Strict correct | Strict accuracy | Auxiliary option accuracy |
| --- | ---: | ---: | ---: |
| Plain | 1,351 / 1,744 | 77.47% | 77.47% |
| Ordinary temporal T0 | 1,360 / 1,744 | 77.98% | 77.98% |
| CCM T1 | 1,353 / 1,744 | 77.58% | 77.58% |

| Frozen primary contrast | Difference | 95% source-cluster interval |
| --- | ---: | ---: |
| T1 minus Plain | +0.115 pp | [−0.621, +0.859] pp |
| T1 minus T0 | −0.401 pp | [−0.919, +0.116] pp |

Bootstrap: 4,000 source-cluster draws, seed 23, original frozen manifest order. The predeclared requirement was both point gains ≥2 pp and both lower bounds >0. It was not met. The narrow upper bounds do not support treating this result primarily as a power problem for a +2pp effect in the tested regime.

## Format alignment is distinct from architectural improvement

| Untrained reference | Strict correct | Strict accuracy | Auxiliary option accuracy | Valid output format |
| --- | ---: | ---: | ---: | ---: |
| Original, matched mixed layout | 691 / 1,744 | 39.62% | 76.66% | 53.33% |
| Original, full32 visual layout | 877 / 1,744 | 50.29% | 79.30% | 64.11% |

Training makes letter-only output reliable. The large strict-score increase over Original-mixed therefore must not be described as a comparably large improvement in visual memory or understanding. T1's auxiliary option accuracy rises only 0.917 pp over Original-mixed. Original-full32 receives more visual tokens and is an untrained extra-budget reference; it is not a matched full-visual-trained C1 or an attribution control.

## Verified engineering and cost limits

[final_evaluation_audit.json](final_evaluation_audit.json) independently verifies all five complete 1,744-row outputs and shard coverage, raw-token decoding with the local tokenizer, strict parsing/counts, model/source/adapter/manifest identities, actual shared frames/RGB/native prompts, causal PTS, paired intervals and the failed progression decision. It reproduces published numbers within 1e-10 and finds zero stored-correctness disagreements. It loads no model weights for inference.

The three [training audits](training-audit-t1.json) verify checkpoint file integrity, optimizer/four-rank RNG state, 128 updates, 2,048 unique scheduled QAs and finite real LoRA/module gradients and updates. See also [Plain](training-audit-plain.json) and [T0](training-audit-t0.json).

| Arm | Added module parameters | Training update wall time | Peak allocated/rank |
| --- | ---: | ---: | ---: |
| Plain | 0 | 719.68 s | 10.155 GiB |
| T0 | 1,057,152 | 760.22 s | 10.160 GiB |
| T1 | 854,240 | 2,107.38 s | 10.159 GiB |

These wall times cannot isolate module throughput: T1 constructed the shared frozen-vision cache; the controls reused it. They also exclude startup hashing/loading. The apparent threefold wall-time difference is not evidence that CCM itself is three times slower.

Actual model source: `4c7d33195c067b430e34a6ca6f3547260a744d51`. Run root: `/data/yyy/tracevl-runs/t1-mainline-20261130-001`; final checkpoints: `train/{t1,plain,t0}/checkpoint-000128`. The [published result](evaluation_report.json) and [execution revision](evaluation_execution_revision.json) retain the fixed protocol and the actual two-arm inference waves. The unused V2 qualification optimization was not deployed or activated.

## OVO hold and selected next step

The original fixed32 protocol holds the entire 674-question OVO cohort because 12 queries expose too few distinct causal frames. No 662-question replacement score was produced. All 1,744 NExT-QA questions remain in the primary analysis; no source/answer filtering was used to improve scores.

**Selected next action: evaluate the same frozen checkpoints on all 674 OVO questions under a separate capped-prefix warm-up protocol, without new training.** Keep the original failed NExT progression and fixed32 OVO hold unchanged. Do not launch the proposed 2,500-update CCM expansion from this pilot.

[ovo-warmup-next-config.json](ovo-warmup-next-config.json) fixes source `217370359b7809b70126d98bf45148b7566cf9c9`, existing final 128 weights, a new output namespace and the opt-in `--allow-short-prefix` policy. It chooses `2*min(16,floor(available_causal_frames/2))` distinct frames, preserving query times and all IDs. Full inventory verification gives 662 queries at 32 frames; the remaining 12 use 18–28 frames:18×2,20×2,22×3,24×2,26×2,28×1. All satisfy CCM's existing minimum-history guard. [The inventory](ovo-warmup-frame-inventory.json) records every affected ID.

The adapter passed 35 relevant A100 CPU tests and lint. Its new GPU evaluation has **not started**. Before full scoring, stage/profile metadata and frozen visual observations with byte/parity checks to avoid repeated full-video work. Report complete BT/RT task macros, strict/option scores, format errors and the warm-up stratum. A later fixed-checkpoint memory-value knockout is a mechanism diagnostic if needed, not a rescue of the failed primary comparison.

These are reused public-development cohorts with an internal native prompt and sampled-prefix protocol, not full official OVO/FAR/StreamingBench scores. Publication-level novelty, broader generalization and continuous-stream memory remain unestablished.
