# TRACE-VL model and paper execution

## User correction — 30 November 2026

The user identified drift from the agreed mainline. The objective is a trained video-understanding VLM and a validated core architecture, with public comparisons to Mage-VL/MOSS-VL. Read `docs/core_vlm/mainline.md` and `docs/core_vlm/mainline_reset_20261130.md` as the controlling scope.

QA loss must update the language-model adapters. In an architecture comparison it must also train the added visual/temporal/memory module. A frozen vision encoder is allowed; a frozen VLM plus a separately fitted router is not the main model deliverable.

## Current work queue

1. Reuse and reconcile existing trained full/grid/ordinary-temporal/Causal/Static checkpoints, their original initialization, data, input budget and evaluation contracts. The early 1,000-update full-visual C1 already exists; the later 40K models are pooled and do not constitute a matched expanded full-visual control. Current remote bytes must be checked before reuse. Do not recreate completed baselines or compare incompatible old/new scores as a common table.
2. Lock one core model architecture and one joint video-QA training configuration, alongside the matched ordinary-LoRA and temporal controls. T1 remains unresolved. Specify sequence length, current-detail representation, causal state lifecycle, gradient paths and detach boundaries. A proposed utility writer is not a selected or implemented core method.
3. Validate actual joint gradients and resource use, then run the model training on A100. Profile 32/64-frame feasibility before fixing the expanded budget; do not claim those lengths already work. Existing real MC/video-QA data serves model training, not a new standalone router-calibration research branch. Preserve source separation and final evaluation data.
4. Evaluate actual trained checkpoints on the pinned public interfaces. Retain the strong original dense-recent baseline and matched trained controls; complete OVO coverage and StreamingBench, then author-native and controlled-budget Mage/MOSS comparisons. Training, data and context differences must remain visible.
5. Write the paper around the resulting trained architecture and matched results. The current LaTeX is an evidence draft; unselected memory hypotheses and diagnostics must not stand in for the main method or a submission-ready paper.

The next substantive delivery is a model/architecture training release and its checkpoint/evaluation, not another frozen-head CE table. No new training has been launched by this course correction.

## Closed supporting work

The original/Plain/Reservoir OVO table, spatial compression control, role intervention, native/weak-supervision reader pilots, utility-gate transfer and single CPU replay are complete. Their raw outputs and negative results remain preserved. Relevant model-design constraints are: the tested spatial compression loses current detail; old visual values can help some historical questions; a small free-text utility fit does not establish cross-task accuracy improvement.

- `docs/complementary_memory/ovo_generative_results_20261130.md`
- `docs/complementary_memory/ovo_spatial_results_20261130.md`
- `docs/complementary_memory/completed_reader_experiments_20261129.md`
- `docs/complementary_memory/ovo_protected_gate_results_20261130.md`

No new router variants, entropy tuning, independent writer/readout probes or 128/32-video MC-router calibration are scheduled. The latter preparation never reached A100 submission; no remote process or data root was created. Local scripts remain unscheduled artifacts. Do not ask the user to repair terminal connectivity for this withdrawn branch.

Tests, lineage checks and numerical audits support an actual model experiment. They are implementation evidence and are not reported as model improvement. The existing authoring-PC restriction remains: no project tests, lint or model execution locally; use A100 or hosted CI when those checks are needed.
