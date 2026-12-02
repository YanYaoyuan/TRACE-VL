# Paired full-history training: complete results, 3 December 2026

**The NExT-QA benefit of retaining native historical detail replicated, but this
training run did not establish an additional NExT benefit from training at the
full-history layout.** The continued grid checkpoint scored **80.167% with
grid inputs and 84.000% with full inputs**. The full-trained checkpoint scored
**83.500% with full inputs**. Its primary comparison against grid-trained/full-read
has NLL difference **−0.01431 [−0.03281, 0.00471]** and accuracy difference
**−0.500 pp [−1.833, 0.833]**: both intervals cross zero. This is uncertainty
about extra training adaptation, not evidence that the two training layouts
are equivalent.

The full/full versus grid/grid pipeline improves NExT accuracy by **3.333 pp
[1.000, 5.667]**, with the accepted additional tokens and compute. OVO provides
a narrower positive signal: at the same full-history inference layout,
full-layout training improves gold-option NLL, while its accuracy gain remains
uncertain. Neither dataset is an official benchmark score.

Execution completed at **18:38:04 China time on 2 December 2026**, approximately
**6h 28m 37s after formal training entered at 12:09:27**. Both training arms
finished 256 updates /4,096 QA presentations, and all six evaluation populations
finished **3,822 answers before quality analysis**. The final paired training
audit passed. This report is dated 3 December, when the completed results were
retrieved.

## Complete results

Both checkpoints start from the same latest F weights and use the same replayed
balanced 4,096-QA curriculum, initialization, global shuffled QA order, seed17,
fresh AdamW and 256-update schedule. Only the existing 6,193,152 LM LoRA
parameters train. There is no added compressor or memory module.

| Configuration | Training layout | Read layout | NExT correct /600 | NExT accuracy | NExT gold NLL | OVO correct /674 | OVO accuracy | OVO gold NLL |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `grid_grid` | Grid4 | Grid4 | 481 | 80.167% | 0.61968 | 384 | 56.973% | 1.17545 |
| `grid_full` | Grid4 | Native dense | 504 | 84.000% | 0.51252 | 377 | 55.935% | 1.19973 |
| `full_full` | Native dense | Native dense | 501 | 83.500% | 0.49821 | 380 | 56.380% | 1.14022 |

Every NExT configuration covers the same 600 questions /300 sources and exactly
128 actual frames per question. Every OVO configuration covers the same 674
questions /260 sources, preserving valid short prefixes. Native observations
are matched across configurations; the changed interface retains more tokens,
not additional raw frames.

All differences below are left configuration minus right configuration.
Negative NLL favors the left; positive accuracy favors the left. Intervals are
paired source-cluster bootstrap95% intervals, 4,000 draws, seed23, question
weighted. They are exploratory, without multiple-comparison adjustment.

| Dataset | Contrast | Accuracy difference, pp [95% interval] | NLL difference [95% interval] |
|---|---|---:|---:|
| NExT | `full_full − grid_full`: training adaptation, same inference budget | −0.500 [−1.833, 0.833] | −0.01431 [−0.03281, 0.00471] |
| NExT | `full_full − grid_grid`: complete pipelines | +3.333 [1.000, 5.667] | −0.12147 [−0.16923, −0.07352] |
| NExT | `grid_full − grid_grid`: inference-layout control | +3.833 [1.333, 6.333] | −0.10715 [−0.15974, −0.05762] |
| OVO | `full_full − grid_full`: training adaptation, same inference budget | +0.445 [−0.963, 1.864] | −0.05951 [−0.07808, −0.04090] |
| OVO | `full_full − grid_grid`: complete pipelines | −0.593 [−3.139, 1.939] | −0.03523 [−0.08712, 0.01517] |
| OVO | `grid_full − grid_grid`: inference-layout control | −1.039 [−3.797, 1.786] | +0.02428 [−0.02919, 0.07797] |

The cross-read control matters: most of the measured NExT pipeline improvement
is already available by using native dense inputs with the continued grid
weights. Recovering that gain is not evidence of extra full-layout training
benefit. OVO NLL supports some adaptation to the full interface, but it does
not establish an accuracy improvement or stronger cross-dataset generalization.
The frozen parent's earlier 83.833% is historical context; the paired training
comparison here uses the two newly trained checkpoints.

## OVO realtime and task-level checks

The six-task equal-weight realtime accuracy means are **61.9371% grid/grid,
61.8836% grid/full and 62.0019% full/full**. Full/full minus grid/full is
**+0.1183 pp [−1.8234, 2.1847]**; full/full minus grid/grid is
**+0.0648 pp [−3.4939, 3.7117]**. Both task-macro accuracy intervals cross zero.
Question-weighted realtime results are separately reported in the JSON; their
accuracy point estimates differ from these task-macro values. No automatic
retention gate was imposed, and these intervals establish neither improved nor
equivalent realtime accuracy.

An exploratory per-task warning is ASI: full/full versus grid/grid accuracy is
**−5.000 pp [−10.000, −1.250]** on 80 questions /80 sources. This unadjusted
task-level contrast warrants inspection; it is not promoted into a confirmatory
claim or used to select a favorable task after the result. Overall OVO accuracy
does not show an established pipeline improvement.

## Observed cost

| Training arm | Updates | QA presentations | Mean seconds/update | Sum of recorded update times | Maximum allocated memory |
|---|---:|---:|---:|---:|---:|
| Grid | 256 | 4,096 | 12.8171 | 54m 41s | 10.1555 GiB |
| Full | 256 | 4,096 | 49.7349 | 3h 32m 12s | 12.0560 GiB |

The observed full/grid mean update-time ratio is **3.88×**. Full ran first with
a fresh dense-feature cache and grid subsequently reused that cache. These
times include different cache/startup conditions and omit separate setup,
checkpoint/evaluation overhead; they are not an isolated layout-cost or matched
cold-cache throughput benchmark.

On NExT600, mean prefix length is **1,737.775 tokens for grid/grid versus
4,724.315 for both full-read configurations**, a **2.72×** increase. Mean LM
generation times are 0.7453, 1.3143 and 1.2975 seconds for grid/grid, grid/full
and full/full respectively. End-to-end timing also depends on feature-cache
warmness. Additional compute is an accepted cost, not an equal-budget gain.

## Execution evidence and scope

The executed source commit remains
`58af13fcad9e78eb3e023e9aec82bf2e04da5071`. The final training audit verifies
common initial LoRA, the same complete schedule and realized rank order, finite
serialized parameters/optimizer, four-rank native parity and both final
checkpoints. Its shared schedule SHA-256 is
`c79b5b4a440d48b2167590e5b8594ea0bb6689ea839c49c84ffd3a84b32824c0`.

- [Complete anonymous A100 report](a100-final-report.json), original A100 SHA-256
  `06ffa5078d41c4023c0c8e07eabbead6dd3e10717d7c52e85200ed21c0436c3b`.
- [Final paired training audit](a100-final-training-audit.json), original A100
  SHA-256 `8db8cded5e3fc187db223339e811a97b7ade6d45a57c8ed6bcee826452dfa1bd`.
- [Independent saved-inference reconstruction](a100-final-integrity.json): all
  3,822 raw answers and option-logit NLLs reproduced on A100.
- [Prospective protocol](PROTOCOL_20261202.md) and [start/admission record](STARTED_20261202.md).

The 600-question cohort is reused exploratory development: it identified this
compression hypothesis. OVO674 is also repeatedly used development. Source
exclusions cover documented current-F training lineage, documented mainline
development and local run inventories. The wider NAS legacy exposure audit
remains incomplete; no project-wide untouched, pretraining-purity or perceptual-
duplicate-purity claim is made. One paired training seed does not establish
across-seed robustness. There is no new trainable module, continuous-state
stream-memory demonstration or official benchmark score in this result.

The independent A100 saved-inference audit **passed at 00:24:00 China time on
3 December**. It reconstructed all 3,822 strict answers and gold-option NLLs
from the pinned manifests, raw generated answers and option logits; verified
all six run/prediction artifact pairs and all file bytes in both final
checkpoints; and confirmed identical observations, prefix lengths and native
token counts for the same-layout `full_full`/`grid_full` comparison. This
checks saved execution and arithmetic without repeating model inference.

For the primary full/full minus grid/full comparison, NExT has six gains and
nine losses, net−3 correct; OVO has 15 gains and 12 losses, net+3. Full/full
minus grid/grid has 36/16 gains/losses on NExT and 42/46 on OVO. These paired
counts agree with the complete accuracy totals and retain the uncertainty
reported above.

Raw QA, source identifiers, media, checkpoints and predictions remain on A100.
No project imports, tests or models ran on the authoring PC for this report.

## Next work

Preserve both final checkpoints and the cross-read evidence. Prioritize the
remaining public-protocol input/runner admission and evaluate these fixed
checkpoints under that protocol. Inspect OVO task-level behavior and coverage
of the training data and curriculum before choosing a new training intervention.
The NExT primary result does not justify automatically repeating the same
curriculum for longer or expanding its replay scale. This queue schedules no
additional training, automatic model promotion or new architecture claim.
