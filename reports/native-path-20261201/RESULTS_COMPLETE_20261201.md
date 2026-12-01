# Native-path controls: complete development comparison

R and F each trained for256 updates /4,096 QA presentations on2,418 distinct TRAIN QAs /833 sources, from the same authenticated Plain128 LoRA. There are no added visual/reader parameters. All six new evaluations passed their complete-input gates before quality was inspected.

This is offline uniform128-frame sampled-prefix evaluation. Initial recent is re-evaluated under this exact observation; the old Plain32 score is not used as a matched reference. R versus initial measures additional recent-path training. F versus R changes history, token budget and computation; it is not a pure isolated-causality comparison.

## nextqa

| Subject | Strict correct | Strict % | Choice correct | Choice % | Valid format | Gold-option NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| initial_recent | 1192/1744 | 68.349 | 1192/1744 | 68.349 | 1744/1744 | 0.907096 |
| recent | 1252/1744 | 71.789 | 1252/1744 | 71.789 | 1744/1744 | 0.761972 |
| full | 1431/1744 | 82.053 | 1431/1744 | 82.053 | 1744/1744 | 0.487956 |

Positive NLL gain favors R over initial, or F over R respectively. Accuracy gains use the same alternative-minus-reference direction.

| Contrast | NLL gain [95% CI] | Strict gain pp [95% CI] | Choice gain pp [95% CI] |
| --- | ---: | ---: | ---: |
| training_recent_vs_initial | +0.14512 [+0.11094, +0.17853] | +3.44037 [+1.54810, +5.25736] | +3.44037 [+1.54810, +5.25736] |
| history_full_vs_recent | +0.27402 [+0.22454, +0.32408] | +10.26376 [+8.12861, +12.63291] | +10.26376 [+8.12861, +12.63291] |

Per-task counts, actual-frame inventory and source-paired task-macro intervals are retained in final_report.json.

## ovo

| Subject | Strict correct | Strict % | Choice correct | Choice % | Valid format | Gold-option NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| initial_recent | 402/674 | 59.644 | 402/674 | 59.644 | 674/674 | 1.006564 |
| recent | 375/674 | 55.638 | 375/674 | 55.638 | 674/674 | 1.067307 |
| full | 382/674 | 56.677 | 382/674 | 56.677 | 674/674 | 1.117195 |

Positive NLL gain favors R over initial, or F over R respectively. Accuracy gains use the same alternative-minus-reference direction.

| Contrast | NLL gain [95% CI] | Strict gain pp [95% CI] | Choice gain pp [95% CI] |
| --- | ---: | ---: | ---: |
| training_recent_vs_initial | -0.06074 [-0.10513, -0.01574] | -4.00593 [-6.55288, -1.43051] | -4.00593 [-6.55288, -1.43051] |
| history_full_vs_recent | -0.04989 [-0.12514, +0.02604] | +1.03858 [-2.25249, +4.60271] | +1.03858 [-2.25249, +4.60271] |

Available OVO task-category macros, kept separate; no official overall score:

| Category | Subject | Strict macro % | Choice macro % | NLL macro |
| --- | --- | ---: | ---: | ---: |
| backward | initial_recent | 49.755 | 49.755 | 1.145499 |
| backward | recent | 40.275 | 40.275 | 1.397395 |
| backward | full | 48.656 | 48.656 | 1.284155 |
| realtime | initial_recent | 68.320 | 68.320 | 0.865791 |
| realtime | recent | 66.183 | 66.183 | 0.846707 |
| realtime | full | 63.204 | 63.204 | 0.993719 |

Per-task counts, actual-frame inventory and source-paired task-macro intervals are retained in final_report.json.

## Context and limits

Both signs are reported; no requirement that both contrasts be positive is imposed. Strict, option and format results remain separate. These reused development cohorts, one seed and short training do not establish a new architecture, continuous streaming memory, or publication-level generalization.

Optional T2 unary comparison status: identity-gated contextual comparison.
Any S−R comparison has extra reader parameters and a different trained path. It is contextual rather than isolated capacity-matched attribution. Its signed estimates and identity evidence are in final_report.json.

Training checkpoint integrity, identical QA/LR schedules and initial LoRA, zero added-module parameters, real LoRA gradients/updates, executed source hashes and shared observations were audited. Costs include the realized cache/preparation work; they are not isolated module throughput.

## Optional T2 unary S versus R

Positive accuracy differences are S−R; positive NLL(R)−NLL(S) favors S. S has extra reader parameters.

| Dataset | S−R strict pp [95% CI] | S−R choice pp [95% CI] | NLL(R)−NLL(S) [95% CI] |
| --- | ---: | ---: | ---: |
| nextqa | -0.57339 [-1.71398, +0.51815] | -0.57339 [-1.71398, +0.51815] | -0.02484 [-0.04040, -0.01006] |
| ovo | -2.81899 [-4.97307, -0.76321] | -2.81899 [-4.97307, -0.76321] | -0.09001 [-0.11477, -0.06645] |
