# TRACE-VL model and paper execution

## User correction — 30 November 2026

The user identified drift from the agreed mainline. The objective is a trained video-understanding VLM and a validated core architecture, with public comparisons to Mage-VL/MOSS-VL. Read `docs/core_vlm/mainline.md` and `docs/core_vlm/mainline_reset_20261130.md` as the controlling scope.

QA loss must update the language-model adapters. In an architecture comparison it must also train the added visual/temporal/memory module. A frozen vision encoder is allowed; a frozen VLM plus a separately fitted router is not the main model deliverable.

## Current work queue

1. Run the newly selected candidate with matched controls while reconciling existing trained assets for reuse. The early 1,000-update full-visual C1 already exists; the later 40K models are pooled and do not constitute a matched expanded full-visual control. Check remote bytes, initialization, data and input/evaluation contracts before reuse. Do not recreate completed baselines or combine incompatible old/new scores into one common comparison.
2. **Architecture and first recipe are locked and implemented:** T1 is `CausalCorrespondenceMemoryPool` (CCM), with fixed-pooling Plain and ordinary causal temporal T0 controls. Use the [frozen pilot contract](../docs/core_vlm/t1_causal_memory_20261130.md), not the archived utility writer. The implemented baseline is commit `4c7d331`. A100 lint and 85 contract tests passed; all three four-rank engineering flows saved and verified checkpoint 2 with matched LoRA initialization and QA order. The T1 pilot has completed six real updates; final comparisons and accuracy gain remain pending. See the [runtime receipt](../reports/t1-mainline-20261130/runtime-001.json).
3. Qualify the exact 32-frame inputs, validate real LoRA/module gradients, resource use and checkpoint recovery, then complete the fixed 128-update joint-QA pilot on A100. Existing real MC/video-QA data trains the model directly. Preserve source separation and final evaluation data. A later 64-frame capacity run requires a new identified configuration; do not silently alter this pilot's input budget.
4. Evaluate actual trained checkpoints on the pinned public interfaces. Retain the strong original dense-recent baseline and matched trained controls; complete OVO coverage and StreamingBench, then author-native and controlled-budget Mage/MOSS comparisons. Training, data and context differences must remain visible.
5. Write the paper around the resulting trained architecture and matched results. The current LaTeX is an evidence draft; unselected memory hypotheses and diagnostics must not stand in for the main method or a submission-ready paper.

The next substantive delivery is the final 128 model checkpoints and matched QA evaluation. The six observed T1 updates show real parameter learning, not an accuracy improvement. Subsequent progress reports must cite the observed stage, checkpoint and metrics.

## Selected T1 and frozen pilot

The frozen Qwen vision tower produces dense features for **32 actual sampled frames**, or 16 two-frame blocks (`--steps 16`). Historical blocks 1–14 each contribute 16 tokens in a 4×4 grid. The final two retain their original dense features and native M-RoPE coordinates. All blocks enter one native LM prefix; native text, timestamps and answer continuation keep their coordinates.

CCM maintains 16×96 question-independent visual state scalars. Current region queries attend over all previous region states and transport old visual values across regions. Aligned state predicts a compact current appearance; signed innovation conditions nonlinear patch scores and an output residual. A GRU updates the aligned state with the current visual summaries and elapsed time. A fixed mean-pooled appearance anchor, zero-initialized patch scorer and zero-initialized output projection make initial outputs exactly Plain. There is no auxiliary prediction loss, retrieval head or separately fitted gate. The internal appearance prediction is not claimed to be calibrated.

QA gradients update LM LoRA and the added module jointly. Frozen dense vision features may be shared across arms; learned compressor outputs and LM prefixes are not detached caches. Visual state is unrolled without detach within the supplied window. Every question resets visual state and starts a fresh LM prefill (`cache=None`, `use_cache=False`). This is bounded causal sampled-prefix training, **not continuous full-source LM memory or full-source BPTT**.

| Arm | Historical representation | Trainable components |
| --- | --- | --- |
| Plain | Fixed 4×4 mean pooling | LM LoRA |
| T0 | Existing ordinary causal temporal adapter over pooled features | LM LoRA + temporal adapter |
| T1 | CCM correspondence, signed innovation and recurrent visual state | LM LoRA + CCM |

All arms start from the same original Qwen3.5-4B weights and identical fresh LoRA, retain the same dense recent blocks, and use the same realized example order, positions, answer loss and schedule. Visual tokens per question are `14 × 16 + 2 × H × W`, where H×W is the actual merged dense grid. CCM's recurrent state adds 1,536 scalars (6,144 FP32 bytes per source at inference), besides its parameters, emitted outputs and LM resources. Added parameters, FLOPs, elapsed time and peak memory must be measured; only the input layout/budget is matched.

| Setting | Frozen value |
| --- | --- |
| Training population | Qualified TRAIN rows from the existing 39,997-MC-QA manifest; every technical exclusion recorded, source splits preserved |
| Observation | 32 distinct chronological frames; 65,536 pixels; actual-PTS causal selection with declared native-index/FPS prompt timestamps |
| Distributed batch | 4 GPUs × microbatch 1 × accumulation 4 = 16 QA presentations/update |
| Schedule | 128 updates, checkpoint every 32; 2,048 QA presentations/arm, not a full 40K pass |
| Initialization / LoRA | Original Qwen3.5-4B; fresh rank 8, alpha 16, dropout 0 |
| Optimizer | AdamW, LR 2e-5, zero weight decay; shared cosine schedule with 0.1 terminal multiplier; clip 1 |
| Seed / objective | Seed 17; mean per-question answer-token CE including EOS; no auxiliary loss |

The flow must verify finite, nonzero LoRA and module gradients and actual optimizer movement separately. For CCM, correspondence/query/key, predictor, recurrent and decay paths must activate after the first zero-projection update. At least three historical blocks are required. Checkpoints must include and reload both LoRA and `temporal.*` weights with optimizer/RNG state and identity checks. These are engineering conditions; only matched trained QA scores, uncertainty and cost can establish useful architecture behavior.

The paper currently contains the implemented method and this running pilot protocol. Runtime checks and initial parameter updates do not establish candidate accuracy gain, publication-level novelty or an official benchmark score.

## Closed supporting work

The original/Plain/Reservoir OVO table, spatial compression control, role intervention, native/weak-supervision reader pilots, utility-gate transfer and single CPU replay are complete. Their raw outputs and negative results remain preserved. Relevant model-design constraints are: the tested spatial compression loses current detail; old visual values can help some historical questions; a small free-text utility fit does not establish cross-task accuracy improvement.

- `docs/complementary_memory/ovo_generative_results_20261130.md`
- `docs/complementary_memory/ovo_spatial_results_20261130.md`
- `docs/complementary_memory/completed_reader_experiments_20261129.md`
- `docs/complementary_memory/ovo_protected_gate_results_20261130.md`

No new router variants, entropy tuning, independent writer/readout probes or 128/32-video MC-router calibration are scheduled. The latter preparation never reached A100 submission; no remote process or data root was created. Local scripts remain unscheduled artifacts. Do not ask the user to repair terminal connectivity for this withdrawn branch.

Tests, lineage checks and numerical audits support an actual model experiment. They are implementation evidence and are not reported as model improvement. The existing authoring-PC restriction remains: no project tests, lint or model execution locally; use A100 or hosted CI when those checks are needed.
