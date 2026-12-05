# TRACE-VL model and paper execution

## Latest execution - 1 December 2026

The [complete native comparison](../reports/native-path-20261201/COMPLETED_20261201.md) finds F82.053% versus R71.789% on NExT-QA, +10.264pp [8.129,12.633], with favorable NLL. Both original and anonymous independent audits pass. OVO transfer remains weaker than the common initializer. Native history has clear development headroom, but a new architecture is not yet validated.

The [balanced three-arm follow-up is complete](../reports/native-calibration-20261201/COMPLETED_20261201.md): continued F reaches NExT-QA82.7408%/OVO57.4184%, while conserved calibration reaches82.7982%/57.8635%. Both predeclared added-module NLL intervals cross zero, so the calibration progression criterion is not passed. Continued-F NLL improves over common F256 on both cohorts; further training and curriculum are not isolated from each other. All three final checkpoints, eight complete populations and private/public independent audits pass. Keep continued F as the simplest public-protocol reference and do not expand this module recipe. Read `native_calibration_results.tex` for the full outcome. The implemented T2 method and its completed negative comparison remain archived. Read native_path_results.tex, claims.json and the completion record for current boundaries. Earlier records below are historical.

## User correction — 30 November 2026

The user identified drift from the agreed mainline. The objective is a trained video-understanding VLM and a validated core architecture, with public comparisons to Mage-VL/MOSS-VL. Read `docs/core_vlm/mainline.md` and `docs/core_vlm/mainline_reset_20261130.md` as the controlling scope.

QA loss must update the language-model adapters. In an architecture comparison it must also train the added visual/temporal/memory module. A frozen vision encoder is allowed; a frozen VLM plus a separately fitted router is not the main model deliverable.

## Historical T1 queue - 30 November 2026

1. **The matched pilot is complete:** Plain, ordinary temporal T0 and CCM T1 each reached the fixed four-GPU checkpoint 128, with 2,048 QA presentations per arm. All three training/checkpoint audits passed. The implemented baseline is commit `4c7d331`; the [frozen training contract](../docs/core_vlm/t1_causal_memory_20261130.md) remains unchanged.
2. **All five NExT-QA development arms are complete:** T1, Plain, T0, Original-mixed and extra-budget Original-full32 each cover all 1,744 questions. Independent final evaluation verification passed. Read the [completed results](../reports/t1-mainline-20261130/final_results.md) and [independent audit](../reports/t1-mainline-20261130/final_evaluation_audit.json). T1's architecture gain remains unvalidated; the frozen exploratory progression criterion failed.
3. **The entire fixed-32-frame OVO674 cohort remains held.** Twelve early queries lack 32 distinct causal frames. No questions were dropped, no query times were shifted, and no 662-question substitute score is reported. The separate maximum-32-frame warm-up adapter, commit `2173703`, passed 35 A100 tests but has not launched evaluation. Its audited input inventory is 662 questions at 32 frames and 12 at 18–28 frames. It reuses the final checkpoints and requires no retraining; it must use its own source/protocol/output identity rather than modify the frozen current cohort.
4. Do not automatically expand to 2,500 updates, add training seeds or start a 64-frame run based on this pilot. The next planned inference step is the separately frozen all-674 OVO warm-up evaluation. Reassess the candidate after that bounded development readout; it does not amend the failed NExT primary or establish continuous streaming memory. Full official OVO/StreamingBench and author-native versus controlled-budget Mage/MOSS comparisons remain outstanding.
5. Keep the paper aligned with the implemented model, actual checkpoints and matched results. Earlier trained assets remain available for reuse: the 1,000-update full-visual C1 exists, while later pooled 40K models are not a matched expanded full-visual control. Do not recreate completed training or combine incompatible old/new scores. The LaTeX remains an evidence draft, with novelty and a useful architectural improvement unvalidated.

The model/checkpoint deliverable now exists. The completed primary result is a small, uncertain T1–Plain difference and no established T1 advantage over T0. Progress reports must separate recoverable joint training, output-format adaptation, architectural gain and official benchmark coverage.

## Completed NExT-QA pilot

The fixed final checkpoints were evaluated on the reused official-validation subset of 1,744 questions from 200 source videos. Every arm uses the same 32 actual sampled frames, internal native MC prompt and raw full-vocabulary greedy decoding capped at eight tokens. T1/Plain/T0/Original-mixed share the historical 4×4 plus dense-recent token layout. Original-full32 retains full visual density over those same frames and is explicitly an extra-budget reference. Auxiliary first-token option scores do not constrain the generated text.

| Arm | Strict correct / 1,744 | Strict accuracy | Auxiliary choice accuracy | Valid MC format |
| --- | ---: | ---: | ---: | ---: |
| Plain | 1,351 | 77.4656% | 77.4656% | 100.0000% |
| T0 temporal | 1,360 | 77.9817% | 77.9817% | 100.0000% |
| T1 CCM | 1,353 | 77.5803% | 77.5803% | 100.0000% |
| Original-mixed | 691 | 39.6216% | 76.6628% | 53.3257% |
| Original-full32, extra budget | 877 | 50.2867% | 79.3005% | 64.1055% |

The frozen primary is strict raw-greedy accuracy. Paired source-cluster bootstrap intervals use all 200 source groups, 4,000 draws and seed 23:

- T1 minus Plain: **+0.11468 pp**, 95% CI **[−0.62119, +0.85861]**.
- T1 minus T0: **−0.40138 pp**, 95% CI **[−0.91851, +0.11587]**.

Both intervals cross zero; neither contrast meets the predeclared requirement of at least +2 pp with a positive interval lower bound. This is an exploratory failed progression criterion, not evidence of population equivalence or a universal failure of memory modeling. It does not authorize automatic full-scale training.

The large strict-output differences from Original must be interpreted alongside formatting: Original-mixed has 814 invalid-format responses and Original-full32 has 626, while each trained arm has zero. Original-full32 also has the highest auxiliary option accuracy, 79.30%, under its larger visual-token budget. Strict gains over unadapted weights therefore cannot be assigned wholesale to the proposed visual-memory architecture. The architecture comparison is T1 versus the identically trained Plain/T0 controls.

Independent saved-artifact verification reproduces raw-token decodes, exact coverage and primary paired statistics, alongside audited training checkpoints. Choice accuracy is recomputed from saved option indices, without an independent option-logit model forward. These are one-seed, reused development results under bounded sampled observations—not full official OVO/StreamingBench scores, continuous LM memory evidence or a validated paper contribution.

## Implemented T1 and its historical frozen pilot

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

The completed four-rank flows verified finite, nonzero LoRA/module gradients and actual optimizer movement separately. For CCM, correspondence/query/key, predictor, recurrent and decay paths activated after the first zero-projection update. At least three historical blocks are required. Final checkpoint audits verify both LoRA and `temporal.*` weights with optimizer/RNG state and identity checks, and the three runs preserve matched realized question/LR/token schedules. These are engineering conditions; the completed QA comparison above does not establish useful architectural gain.

The paper now contains the implemented method, completed pilot and failed progression criterion. Real checkpoints and completed evaluation resolve the implementation gap; they do not establish candidate accuracy gain, publication-level novelty or an official benchmark score. The archived supporting ledger below is unchanged.

## Closed supporting work

The original/Plain/Reservoir OVO table, spatial compression control, role intervention, native/weak-supervision reader pilots, utility-gate transfer and single CPU replay are complete. Their raw outputs and negative results remain preserved. Relevant model-design constraints are: the tested spatial compression loses current detail; old visual values can help some historical questions; a small free-text utility fit does not establish cross-task accuracy improvement.

- `docs/complementary_memory/ovo_generative_results_20261130.md`
- `docs/complementary_memory/ovo_spatial_results_20261130.md`
- `docs/complementary_memory/completed_reader_experiments_20261129.md`
- `docs/complementary_memory/ovo_protected_gate_results_20261130.md`

No new router variants, entropy tuning, independent writer/readout probes or 128/32-video MC-router calibration are scheduled. The latter preparation never reached A100 submission; no remote process or data root was created. Local scripts remain unscheduled artifacts. Do not ask the user to repair terminal connectivity for this withdrawn branch.

Tests, lineage checks and numerical audits support an actual model experiment. They are implementation evidence and are not reported as model improvement. The existing authoring-PC restriction remains: no project tests, lint or model execution locally; use A100 or hosted CI when those checks are needed.
