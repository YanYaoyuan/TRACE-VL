# TRACE-VL manuscript workspace

## Latest evidence — 5 December 2026

The [same-weight history triad](../reports/official-history-triad-20261204/COMPLETED_20261205.md)
completed all three 3,035-decision arms on 4 December at 19:04:40 China time.
Full, compressed and recent-only readout score 53.4112%, 52.6564% and 51.3859%
overall. All three overall paired intervals cross zero; this establishes
neither superiority nor equivalence. Full beats compressed on the backward
aggregate by +4.908pp [1.760, 8.059], but full loses to recent-only on realtime
perception by −8.170pp [−11.485, −4.738].

The backward full-versus-compressed gain is mostly HLD: 60 versus 37 correct.
All 186 HLD gold options normalize to “Unable to answer,” so this is improved
correct abstention, not demonstrated recovery of old localized details. Dense
history has no established advantage over compression on EPM or ASI. Both
history arms beat recent-only on ASI and REC, supporting task-specific history
utility without localizing the supporting evidence. This mixed result does not
select a new architecture, and the triad is closed for new work. The next
deliverable is one implemented core operator and model factory with a new QA
training contract, followed by paired joint LM/module training, two checkpoints,
matched public QA evaluation and the paper. Repeated old-evidence review is not
a prerequisite for implementation or training; old-detail recovery remains an
unproven claim.

All arms use the same grid256 weights and acquired sampled frames. Recent-only
consumes the last two sampled blocks/four frames, with compact native MRoPE;
it is not a 1-fps recent-frame baseline. Mean prefix lengths are 4,734/1,767/258
tokens and warm request times are 1.464/0.936/0.520 seconds respectively. These
include hashing, metadata, cached feature loading and generation, and exclude
initialization and queueing. Full timed outputs exactly replay saved GF
generation. This completed diagnostic adds no training or validated method;
intervals are exploratory and broader training-overlap audit remains incomplete.
See [claims.json](claims.json) and the [claim assessment](notes/claim_assessment_20261203.md).

## Latest evidence — 4 December 2026

The [complete local OVO evaluation](../reports/official-full-evaluation-20261204/COMPLETED_20261204.md)
finished all three full-readout models and 9,105 raw answers. Under the pinned
raw-response formula, overall scores are 52.7367% full-trained/full-read,
53.4112% grid-trained/full-read and 52.7535% original4B/full-read. Independent
raw-answer/scorer audit passes. Paired source-cluster intervals do not establish
an overall gain; forward gains accompany backward-tracing losses. These are
full-population local results, not an official submission or a new architecture
claim. Training-overlap audit remains incomplete. All three use full readout;
the subsequent same-weight triad above addresses the readout comparison.
No new training was launched.

## Latest evidence — 3 December 2026

The [paired full-history experiment](../reports/full-history-training-20261202/COMPLETED_20261203.md)
completed both final-256 models and all six development populations. Native
full-history training/readout reaches NExT-QA83.5% versus matched grid80.1667%,
delta+3.333pp[1.000,5.667]. Switching only the grid-trained model's inference
layout reaches84.0%, so added full training has not established an additional
accuracy gain. OVO accuracy remains uncertain, while full training improves
OVO NLL at the same full inference interface. These are development results;
at that stage the full official population was pending. Preserve both trained models
and the native128 route. See the [paper claim assessment](notes/claim_assessment_20261203.md)
for the supported claim, closest prior art and remaining evidence. The older
LaTeX draft contains historical studies and is not yet a submission narrative.

## Latest evidence - 1 December 2026

The [complete native comparison](../reports/native-path-20261201/COMPLETED_20261201.md) finds F82.053% versus R71.789% on NExT-QA, +10.264pp [8.129,12.633], with favorable NLL. Both original and anonymous independent audits pass. OVO transfer remains weaker than the common initializer. Native history has clear development headroom, but a new architecture is not yet validated.

The [balanced three-arm follow-up is complete](../reports/native-calibration-20261201/COMPLETED_20261201.md): continued F reaches NExT-QA82.7408%/OVO57.4184%, while conserved calibration reaches82.7982%/57.8635%. Both predeclared added-module NLL intervals cross zero, so the calibration progression criterion is not passed. Continued-F NLL improves over common F256 on both cohorts; further training and curriculum are not isolated from each other. All three final checkpoints, eight complete populations and private/public independent audits pass. Keep continued F as the simplest public-protocol reference and do not expand this module recipe. Read `native_calibration_results.tex` for the full outcome. The implemented T2 method and its completed negative comparison remain archived. Read native_path_results.tex, claims.json and the completion record for current boundaries. Earlier records below are historical.

## Historical workspace inventory

This is an English working manuscript, not a submission-ready paper. The user has assigned the complete model, experiment and manuscript work to this agent; progress does not depend on another developer's reply.

- `main.tex`: editable manuscript. Completed diagnostic observations are separated from the candidate method and pending experiments.
- `references.bib`: primary-source references; no unverified leaderboard values are copied into comparison tables.
- `claims.json`: claim status and supporting artifacts.
- `execution.md`: remaining model/data/evaluation work, in execution order.

No paper template or venue deadline has been assumed. A six-page local PDF preview (`output/pdf/TRACE-VL_working_draft_20261129.pdf`) has been compiled from the LaTeX, rendered and visually checked. That preview predates the completed role, timed-supervision and OVO development experiments; the current LaTeX includes both completed results. Generated previews are local artifacts rather than tracked repository files. The manuscript records unselected memory hypotheses and completed diagnostics; its final method must follow an actual QA-trained architecture, not a frozen router. Official submission, a successful method comparison, and replication remain outstanding.

The existing result records under `docs/complementary_memory/results/` are the source of completed numeric observations. Cross-role intervention launch and CPU/data audit receipts are retained separately under the workspace's `DOC/experiment-reviews/independent-model-20261129/`. No benchmark test labels are used to create training supervision.

The latest two completed experiments and independent verification are recorded in [the results note](../docs/complementary_memory/completed_reader_experiments_20261129.md). Neither establishes a new memory-method improvement.

The completed [OVO generative development table](../docs/complementary_memory/ovo_generative_results_20261130.md) covers674questions and8,088generated answers. It shows no incremental Reservoir64 gain at the same read policy; oracle routing headroom is labelled as an upper bound. The existing PDF preview predates this table.

The 30 November mainline correction controls further work: [model/training scope and existing assets](../docs/core_vlm/mainline_reset_20261130.md). T1 is not locked. New router-calibration work is withdrawn; the current LaTeX is an evidence draft rather than a selected-writer paper.
