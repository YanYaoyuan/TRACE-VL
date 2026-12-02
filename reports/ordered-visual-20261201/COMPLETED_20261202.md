# Matched native visual-value training — completed 2 December 2026

**The T difference-residual candidate failed the frozen progression criteria. Stop scaling this candidate and preserve the F baseline.** All three final256 models and all six complete development evaluations finished. The controller recorded completion at **03:33:39 China time on 2 December 2026**, approximately **5h 25m 42s** after its 22:07:57 start on 1 December.

## Complete development results

Strict accuracy comes from raw generated option answers; NLL is option-normalized gold-answer negative log likelihood, where lower is better.

| Development cohort | Arm | Correct / questions | Strict accuracy | Gold NLL |
|---|---|---:|---:|---:|
| NExT-QA | F: continued mean-pooling baseline | 1449 / 1744 | 83.0849% | 0.479263 |
| NExT-QA | T: difference residual | 1433 / 1744 | 82.1674% | 0.506195 |
| NExT-QA | S: matched sum residual | 1443 / 1744 | 82.7408% | 0.477029 |
| OVO | F | 385 / 674 | 57.1217% | 1.122411 |
| OVO | T | 375 / 674 | 55.6380% | 1.098369 |
| OVO | S | 391 / 674 | 58.0119% | 1.113836 |

The fixed source-cluster paired bootstrap uses 4,000 draws, seed 23, and 200 NExT source clusters. Its NExT contrasts are below; the JSON receipt preserves full precision.

| T minus control | NLL delta | NLL 95% interval | Accuracy delta, pp | Accuracy 95% interval, pp |
|---|---:|---|---:|---|
| T − F | +0.026932 | [0.006064, 0.048867] | -0.9174 | [-2.3510, 0.4624] |
| T − S | +0.029165 | [0.009075, 0.050523] | -0.5734 | [-1.9757, 0.8060] |

Both primary NLL intervals are wholly above zero: T performs worse on the preregistered primary metric. The strict-accuracy estimates also decline, but both accuracy intervals cross zero; these do **not** establish a statistically significant accuracy decline.

## OVO retention and progression

All six realtime task types are present. Their equally weighted task-macro strict-accuracy contrasts are T−F **−0.5668 pp**, 95% interval **[−4.0185, 3.1134]**, and T−S **−1.5122 pp**, interval **[−4.8706, 1.9610]**. Both lower bounds fail the required **>−1 pp** retention criterion. This means accuracy retention is unestablished, rather than proving a significant perception loss.

Secondary realtime NLL improves against F: T−F **−0.04788 [−0.09261, −0.00402]**. T−S is **−0.04234 [−0.08760, 0.00083]**. This secondary signal does not replace the failed accuracy-retention guardrail or the worse primary NExT NLL. OVO overall accuracy and NLL above are distinct from realtime task-macro metrics.

All three frozen gates are false: both-primary-NLL improvement, practical NExT T−F accuracy gain of at least 1 pp, and established realtime accuracy retention. The resulting decision is **`hold_no_scale_up`**. No threshold, checkpoint or favorable task was selected after observing results.

## Execution evidence and limits

The four-A100 final-training audit passed for F/T/S: 256 updates and 4,096 QA presentations per arm, common initial LoRA, identical complete schedule and realized QA order, identical initial T/S adapter parameters, finite serialized states, and verified checkpoint digests. T/S adapter movement was verified. F has no added visual adapter. These successful engineering checks establish execution integrity; they do not establish architecture benefit.

This is **one paired training seed on repeatedly used development cohorts**, not untouched-test evidence or full official OVO/StreamingBench scores. T/S are capacity and operation matched; F is cheaper. The result argues against expanding this particular candidate under this recipe. It does not show that all temporal adapters or difference-based methods are impossible. The known operator overlaps and the limits of interpreting T−S as directional-order use remain in the prior-art note.

An independent stdlib auditor ran on A100 and passed all 7,254 saved prediction records: pinned source and checkpoint bytes, training/evaluation identities and complete coverage, per-question saved/generated-answer agreement, matched observations, strict answer parsing, and option-logit NLL reconstruction. It exported source/task sufficient statistics without source identifiers or raw QA. A separate portable numeric replay reconstructed all reported aggregates, paired intervals and progression decisions: 58 numeric values matched with maximum absolute error 8.9e-16. This verifies saved inference and arithmetic; it does not repeat model inference or strengthen the statistical scope.

Evidence and frozen context:

- [Complete anonymous paired report](results/final-report.json), SHA256 `93af868ea9dbdfad1a5a52efde0514929de7f06c1eb6018fb8b61e1dc6839fc6`
- [Final three-arm training audit](results/training-audit-000256.json)
- [Controller completion status](results/controller-status.json)
- [Completed training timing](results/training-timing.json); per-update time sums omit setup, checkpoint and evaluation overhead, and the first arm used a cold cache
- [Independent A100 saved-inference audit](results/independent-saved-inference-audit.json) and [numeric replay receipt](results/independent-numeric-replay.json)
- [Anonymous sufficient statistics](results/anonymous-statistics.json.gz) and [bundle hashes](results/bundle-manifest.json)
- [Started execution record](STARTED_20261201.md)
- [Frozen protocol](../../research_proposals/ordered_visual_adapter_20261201/integration/orchestration/protocol.json)
- [Primary-source prior-art review](../../paper/notes/ordered_prior_art_20261201.md)

Raw QA, identifiers, predictions, model checkpoints and detailed logs remain private on A100.

To reproduce the anonymous numerical analysis with Python 3.10+ (no project or model dependencies):

```bash
gzip -dc results/anonymous-statistics.json.gz > /tmp/tracevl-ordered-statistics.json
python3 audit/replay_anonymous.py \
  --statistics /tmp/tracevl-ordered-statistics.json \
  --report results/final-report.json \
  --out /tmp/tracevl-ordered-replay.json
```

The replay requires a fresh output path. Saved FP32 NLL versus reconstructed FP64 NLL uses the original inference-validation tolerance of 1e-6; FP64 aggregate/replay comparisons use 1e-10. The frozen progression thresholds were unchanged. No project tests, lint or models ran on the authoring PC; only document/source operations and analysis of anonymous numeric data ran there.
