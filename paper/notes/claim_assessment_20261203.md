# Paper claim assessment — 3 December 2026

The current native-history route has a useful measured effect. A 3–4 percentage
point gain can support a paper; neither a qualitative leap nor zero additional
compute is a prerequisite. The remaining questions are originality, external
validity and the scope of the claim.

The latest source is the [complete paired experiment](../../reports/full-history-training-20261202/COMPLETED_20261203.md),
with both final-256 checkpoints and all six populations independently audited.
These are reused development populations, not complete official scores.

| Contrast | NExT-QA accuracy change, pp (95% source-cluster interval) | OVO development accuracy change, pp |
|---|---:|---:|
| Full training/full read minus grid training/grid read | +3.333 [1.000, 5.667] | −0.593 [−3.139, 1.939] |
| Grid training/full read minus grid training/grid read | +3.833 [1.333, 6.333] | −1.039 (not an established benefit) |
| Full training/full read minus grid training/full read | −0.500 [−1.833, 0.833] | +0.445 [−0.963, 1.864] |

At the same full inference interface, full-history training improves OVO
gold-option NLL by −0.059512 [−0.078078, −0.040898]. This is adaptation evidence;
it is not an added accuracy gain. Accuracy and NLL must both be reported.
Intervals are exploratory and unadjusted. The observations are the same within
each dataset, but native historical visual tokens and compute are greater than
the compressed layout. The user accepts the cost; report it explicitly.

## Defensible claim now

At fixed observed frames, spatial compression of old visual evidence can be an
important bottleneck for this trained video-QA path. Restoring native historical
detail improves NExT-QA development accuracy, while OVO transfer exposes a
limitation. Inference layout and training adaptation have different effects.

This supports an empirical result and an honest technical report. Full128 plus
existing LM LoRA alone is not a newly established architecture. It does not
demonstrate persistent carried-state streaming memory, a generic memory benefit,
efficient superiority or official benchmark leadership.

## Closest prior art and minimum next evidence

[SimpleStream](https://arxiv.org/html/2604.02317v1) uses the most recent 2/4/8
uncompressed frames sampled at 1 fps, with no separate memory. Its result makes
uncompressed recent context an essential same-backbone control, and limits the
novelty of a claim that more uncompressed frames help.
[Mage-VL](https://arxiv.org/html/2607.24904v1) combines codec-based sparse visual
encoding with pretraining and streaming curricula.
[MOSS-VL](https://arxiv.org/html/2608.15045v1) uses a persistent visual interface
through gated cross-attention with temporal positions and real-time training.
Those mechanisms differ from this bounded fresh-state historical prefill.

1. Freeze the current checkpoints and complete the official OVO protocol,
   including the full FAR population and the pinned upstream scorer. Retain
   same-input original-backbone and recent-only controls. Report all tasks,
   malformed answers and costs.
2. Verify the central history-versus-detail observation on another public video
   task and a second frozen backbone. This tests whether the finding generalizes
   beyond one custom training interface.
3. Let those complete results determine the final contribution: a sufficiently
   general analysis, or one focused training/compression improvement. Require
   matched attribution for any new method claim; do not add modules merely to
   make the diagram appear novel.

A competitive conference paper needs a clear original result or method and
convincing public evidence. The current effect size warrants finishing that
evidence; it does not establish acceptance or a particular venue tier.
