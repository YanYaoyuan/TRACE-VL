# Completed native historical-calibration comparison

The fixed three-arm joint-QA study is complete. Continued native F improves option NLL over the common F256 initializer on both reused development cohorts. Neither temporal-calibration variant establishes an additional benefit over the matched continued-F control; the predeclared joint NLL progression criterion is not passed.

All three update-256 checkpoints and all eight complete inference populations were verified. The independent A100 raw-option-logit/token/context audit passed, followed by a separate replay of the anonymous source-cluster statistics.

## Complete model scores

| Model | NExT-QA correct / 1,744 | Strict % | NLL | OVO correct / 674 | Strict % | NLL |
|---|---:|---:|---:|---:|---:|---:|
| Common F256 initializer | 1431 | 82.0528 | 0.487956 | 382 | 56.6766 | 1.117195 |
| Continued native F | 1443 | 82.7408 | 0.471363 | 387 | 57.4184 | 1.087855 |
| Ordinary temporal bias | 1444 | 82.7982 | 0.471829 | 388 | 57.5668 | 1.088289 |
| Conserved temporal bias | 1444 | 82.7982 | 0.471576 | 390 | 57.8635 | 1.086804 |

Strict raw-greedy and auxiliary choice accuracy agree for every subject. All 9,672 outputs have valid MC format; the small changes are not explained by formatting improvements. Each trained arm uses the same 4,096 unique TRAIN QAs/sources (2,048 general and 2,048 temporal), identical observations/order, common F256 LoRA, fresh AdamW, four ranks and one 256-update pass. Both added modules contain 65,792 parameters.

## Frozen primary: no established conservation benefit

Negative NLL differences favor the left model. Both NExT-QA source-cluster 95% interval upper bounds had to be below zero. This study did not specify a +2 pp accuracy requirement.

| NExT-QA NLL contrast | Difference | 95% CI |
|---|---:|---|
| conserved_minus_none | +0.000213004 | [-0.001464896, +0.001816540] |
| conserved_minus_unnormalized | -0.000252620 | [-0.001680756, +0.001149269] |

**The joint progression criterion is not passed.** Both intervals include zero. The result does not establish equivalence, universal ineffectiveness, or a failure to train the modules. Real gradients, optimizer movement and exact checkpoint loads were verified. Whether the small observed separation reflects bias amplitude, redundant age information or LoRA interaction has not been diagnosed.

| Conserved minus continued F | Accuracy difference, pp | 95% CI | Net correct difference |
|---|---:|---|---:|
| nextqa | +0.057339 | [-0.174622, +0.337458] | +1 |
| ovo | +0.445104 | [-0.309131, +1.223273] | +3 |

The net gains are one NExT-QA answer and three OVO answers, not the total numbers of changed responses. The narrow NExT-QA module interval does not justify repeating the old small-cohort argument that a much larger gain is merely hidden by low power.

## Shared continuation and curriculum effect

Continued F versus its common initializer has favorable NLL intervals on both datasets. These comparisons combine further training and the balanced curriculum; they do not isolate the effect of balancing alone.

| Continued F minus initial F256 | NLL difference | 95% CI | Accuracy difference, pp [95% CI] |
|---|---:|---|---|
| nextqa | -0.016592786 | [-0.025422615, -0.007683083] | +0.688073 [-0.058175, +1.488121] |
| ovo | -0.029339645 | [-0.045170306, -0.014337360] | +0.741840 [-0.529260, +2.139877] |

Both continued-F accuracy intervals include zero, despite higher point accuracies. Relative gains over F256 must not be assigned to the added module. Earlier F-versus-R improvements also change evidence/tokens/compute and are not a calibration comparison.

## OVO available category macros

| Model | Backward strict % | Realtime strict % | Backward NLL | Realtime NLL |
|---|---:|---:|---:|---:|
| Common F256 initializer | 48.6564 | 63.2035 | 1.284155 | 0.993719 |
| Continued native F | 49.8710 | 64.0036 | 1.194470 | 0.997240 |
| Ordinary temporal bias | 50.5888 | 63.8142 | 1.193889 | 0.998835 |
| Conserved temporal bias | 50.6552 | 64.1572 | 1.195069 | 0.995932 |

These category accuracies weight available tasks equally; overall OVO accuracy weights all 674 questions. Category paired intervals and a perception noninferiority margin were not specified. Realtime NLL remains slightly above the initializer in every continued arm. Do not claim proven preservation of current perception or significant category gains from these point estimates.

## Completion and reproducibility

- Controller completed at 18:14 CST on 1 December 2026; the independent audit/bundle completed at 18:15 CST. The reconnect issue delayed reading, not experiment completion.
- A100 raw-unit audit: passed in 26.148 seconds; exact checkpoint file SHA and live tensor receipts, full atomic-unit coverage, saved FP32 option logits to FP64 NLL, raw tokens, context/time provenance and source-cluster statistics verified. No independent tensor deserialization or model/vision rerun.
- Anonymous replay: seven file hashes, 122 numeric comparisons and 167 exact checks passed; maximum absolute discrepancy 2.22e-16. It replays source-cluster sufficient statistics, not raw logits/tokens.
- Source-cluster bootstrap: 4,000 draws, seed 23, question weighting, original lexical source ordering retained through anonymous ranks.
- Release: `9413fbae7eb67a9a76ba33e20e33fa84f5b4d1323c20db6a490f28d854e84d28`.
- Exact final report SHA256: `12eded817fe788f0ece75adb136ddb9a8e9a5ba45f01d499cd28eaebd7e40621`.
- Anonymous archive SHA256: `a17c2d60e39071588731ba38c1dffe3e1de6e73e25e370ce753e7ba693a34479` (57,437 bytes). Raw QIDs, source labels/media maps, logits and private rank maps stay on A100.

The final reports, private-audit receipt, public replay receipt/source and anonymous archive are in `results/`. To reproduce the public numeric analysis, extract the anonymous archive into a fresh directory and run `replay_anonymous_statistics.py --data EXTRACTED --out NEW_RECEIPT_DIR`. No project or model imports are used.

## Decision and next model work

Keep continued native F as the simplest trained reference for public-protocol integration, with conserved calibration retained as an optional matched comparison. Do not expand or add seeds to this calibration recipe based on the current differences. A finite real-GPU engineering admission of the already CPU-checked official-model runner is the next integration step; it uses TRAIN-only engineering inputs and produces no benchmark quality score. Complete official OVO/StreamingBench input/media/protocol qualification remains required.

This is one-seed, reused-development, bounded-prefix QA with a fresh LM invocation per question. It establishes neither a new attention operator, continuous carried-state memory, an official overall benchmark score nor a publication-ready architectural contribution. The broader video-model objective remains open.
