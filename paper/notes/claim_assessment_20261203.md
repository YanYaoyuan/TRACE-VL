# Paper claim assessment — updated 5 December 2026

The current native-history route has a useful measured effect. A 3–4 percentage
point gain can support a paper; neither a qualitative leap nor zero additional
compute is a prerequisite. The remaining questions are originality, external
validity and the scope of the claim.

The latest source is the [complete same-weight history triad](../../reports/official-history-triad-20261204/COMPLETED_20261205.md)
and its [numeric report](../../reports/official-history-triad-20261204/final-report.json).
All three readouts completed 3,035 decisions. Their overall scores are
full53.4112%, compressed52.6564% and recent51.3859%. Overall differences remain
unresolved: full−compressed+0.7547pp [−0.7220, 2.2329],
full−recent+2.0253pp [−0.0171, 4.1954], and
compressed−recent+1.2705pp [−0.5880, 3.2323]. Crossing zero does not establish
equivalence; these intervals also do not fit wholly within the frozen±2pp
practical margin. The intervals use joint paired resampling of642 exact-source-byte
clusters, retaining all644 source records,4,000 draws and seed23. They are
exploratory and unadjusted; OVO has already informed development.

## What the completed public-population control resolves

Full−compressed backward macro is+4.908pp [1.760, 8.059], while full−recent
backward is+8.629pp [4.455, 13.017]. However, most of the first contrast comes
from HLD: full60, compressed37 and recent47 correct. The complete pinned-label
census confirms all186 HLD gold options normalize to “Unable to answer.” This
is correct-abstention accuracy, not evidence that full history recovered an
old local visual detail. No HLD questions are excluded and no public score is
changed by this interpretation.

On EPM, full−compressed is+1.684pp [−3.155, 6.376]; on ASI it is+0.676pp
[−4.700, 6.081]. Dense-over-compressed detail benefit is unresolved on both.
Both history arms improve ASI over recent (94/93/75 correct respectively), and
REC counts are279/247/108 (39.97%/35.39%/15.47%). REC full−recent is+24.499pp
[18.699, 31.089] and compressed−recent+19.914pp [14.713, 25.685]. These support
task-specific usefulness of historical input; neither task labels nor answer
flips prove which earlier segment or detail caused a correct answer.

There is a substantial current-perception tradeoff: full−recent realtime
macro is−8.170pp [−11.485, −4.738], and compressed−recent is−5.647pp
[−8.506, −2.787]. The task profile therefore does not select one of the three
architecture branches as a global explanation. In particular, neither “dense
history always helps” nor “compression and full history are equivalent” is
supported.

The comparison fixes the grid256 checkpoint, acquired frames, prompts and
generation budget. Recent-only consumes the last two sampled blocks/four
frames from that observation; it retains timestamp text and recomputes compact
native MRoPE. It is not SimpleStream's independently sampled1-fps recent input,
nor a pure value-removal intervention. Full timed generation exactly matches
saved GF generation and prior outputs remain immutable. Mean prefix tokens
are4,734/1,767/258 and warm request latency1.464/0.936/0.520seconds for
full/compressed/recent. Timing includes metadata, hashing, warm feature loading,
prefix construction and generation; it excludes initialization and queueing,
and does not measure a separate recent-only acquisition pipeline.

## Earlier matched training evidence

The [complete paired training experiment](../../reports/full-history-training-20261202/COMPLETED_20261203.md)
retains both final-256 checkpoints and six independently audited development
populations. These earlier reused populations provide a different scope from
the completed full OVO population.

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

At fixed observed frames, the NExT-QA development path benefits from a less
compressed historical interface. Full-population OVO now demonstrates a
task-dependent history/current-perception tradeoff, with useful history on
ASI and REC, unresolved dense-detail benefit on EPM/ASI, and an HLD abstention
effect. A general claim that spatial compression loses old localized evidence
has not been established. Inference layout and training adaptation have
different effects.

This supports an empirical result and an honest technical report. No new
training was performed for the triad. Full128 plus existing LM LoRA alone is
not a newly established architecture. It does not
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

1. Preserve completed full-population scores and both trained checkpoints.
   Review both directions of full/compressed/recent answer flips using recorded
   acquired/consumed blocks and native annotations. Keep HLD abstention separate;
   supporting evidence intervals remain unknown until manually verified. Do not
   derive an automatic oracle from this scorer. Any separately requested
   privileged evidence-input diagnostic needs a frozen, explicitly labelled
   oracle protocol and must stay separate from primary scores and training.
2. Pair localized historical-evidence cases with current-perception controls.
   Determine whether a required detail lies in a pooled old block, whether older
   input is needed at all, and where history distracts from a current answer.
   Architecture selection remains deferred until these mechanisms are supported.
3. Any subsequent focused QA-trained method needs a matched fixed-checkpoint/
   training comparison, preserved current-perception performance, explicit
   token/compute costs and independent public confirmation. A second public
   task or backbone would test generality. Full local OVO scores are available;
   official submission and training-overlap certification remain unestablished.

A competitive conference paper needs a clear original result or method and
convincing public evidence. The current effect size warrants finishing that
evidence; it does not establish acceptance or a particular venue tier.
