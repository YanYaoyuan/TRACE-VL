# TRACE-VL model and paper execution

5 December 2026. The active goal is a video-understanding model with a new core operator trained jointly by QA loss, evaluated through paired public QA, and described in a paper supported by those results.

The full-history and fixed-grid native checkpoints remain **LM-LoRA-only baselines**. The new P0 implementation now exists in `research_proposals/protected_state_core_20261205`: native operator, model factory, joint QA trainer, generation path, checkpoint save/load and operator-aware OVO adapters. The implementation gap has been closed; real-QA engineering admission has passed; formal paired training is running and trained-model quality evidence remains pending.

The executing immutable source is `c862edc5438513b39eadf8ff1a60e1518e160162`, staged at `/data/yyy/tracevl-protected-state-core-20261205-003`. As of 5 December at 18:10 China time, both arms passed two real-QA single-GPU updates and four-rank CP2, with actual LoRA/gate gradients and movement, native-zero parity, cached generation and exact checkpoint roundtrips. **Formal four-rank Capacity training has completed 2/256 updates; Protected (256 updates) follows in the same queue. Final checkpoints and public model-quality results do not yet exist.** Stage003 fixed the launch-time deterministic CuBLAS workspace environment; model code and recipe did not change.

The completed history triad is closed and supplies design constraints. Old evidence reconstruction, data archaeology and repeated audits are not prerequisites for the new model. Controlling scope: [mainline](../docs/core_vlm/mainline.md), [new implementation protocol](../research_proposals/protected_state_core_20261205/orchestration/README.md) and [design constraints](../reports/next-core-architecture-20261204.md). Historical queues remain archived in [execution history](execution_history_through_20261205.md).

## Implemented paired intervention

The protected candidate operates in native Gated DeltaNet layers24–26. At the final vision-end boundary, it retains prefix matrix E and initializes question scratch matrix Q to zero. E is protected from subsequent question writes while remaining connected to QA gradients. Native projections and causal convolution are shared. The alternative read combines Q's readout and qE; it is mixed with the original output using a zero-initialized dynamic Linear(hidden→value-head) gate after per-head RMSNormGated and before out_proj. The native visual-prefix path is unchanged.

The Capacity reference uses the same dynamic gate parameterization to rescale the native head output. Both arms start from the same grid256 parent. Trainable gate parameters and training recipe are matched; **extra E/Q state and computation are not matched** and must be reported separately. The gate is token-dependent, and the extra state belongs to each fresh question cache. This is not a demonstrated persistent-stream model. The selected layer group is a frozen heuristic, not a validated causal localization.

Related work already covers recurrent visual memory and disposable question forks. The current within-question protected-prefix readout is a concrete prototype, not an established novelty or efficacy claim.

## Active milestones

1. **Real-TRAIN engineering admission — passed.**
   The operator and complete model/training interfaces are implemented. On A100, require finite nonzero QA gradients and actual optimizer movement separately for gates and LM LoRA, exact native behavior at zero gate, internal teacher/cached parity, and recoverable model, optimizer, RNG, target/EOS and raw-generation checkpoint roundtrips. Both arms have passed these actual GPU checks and two-update four-rank checkpoints; this establishes executability, not model-quality gains.

2. **Four-rank CP2 — passed; formal matched pair — running.**
   Both arms completed two engineering updates on four ranks. Capacity formal training is at 2/256; Protected follows. The formal recipe is the qualified balanced4096 TRAIN records, common grid256 parent, seed17, native sampling capped at128 actual frames, grid4 history and the last two blocks dense. Actual per-example frame counts are recorded and matched between arms. Four ranks use microbatch1 and accumulation4 for global batch16. Each arm trains256 updates with a fresh optimizer, LM-LoRA rate2e-5, gate rate2e-4 and gradient checkpointing. Each process has a13GiB PyTorch allocator cap while sharing A100s with existing jobs. Formal arms may run sequentially; unrelated jobs are never stopped. Engineering checkpoints do not initialize formal training.

3. **Deliver two complete, loadable checkpoints.**
   Save gate and LoRA parameters together with optimizer/RNG state and explicit new release/backend identities. Verify matched parent initialization and actual data order. The existing LoRA-only checkpoint contract cannot certify the added module. Current files provide this path, but final checkpoints and their actual256-update records remain required deliverables.

4. **Run the complete paired public-QA comparison.**
   The new operator-aware OVO evaluator/scorer is implemented. After final checkpoints pass a TRAIN-only smoke with the public prompt forms, evaluate both on the same3035 encoded observations, prompts, raw greedy8 policy and pinned scorer. Score after both populations are complete. Report overall, category and task effects with paired source-byte uncertainty, actual prefix tokens, latency and memory. Keep all644 source records/642 exact-byte clusters. Preserve current-perception performance alongside historical/counting behavior, and co-report the HLD unanswerable-option census: correct abstention is not proof of retrieving older localized detail. The development-exposed OVO results are exploratory. Independent StreamingBench transfer preparation runs in parallel.

5. **Write the paper from the trained model and paired results.**
   The [prototype Methods note](protected_state_method_prototype_20261205.md) now describes the implemented operator. Methods must describe the implemented E/Q intervention, dynamic post-normalization gate, Capacity control, joint QA objective and resource budget. Results must identify actual final checkpoints, the public protocol and measured costs. Keep novelty and usefulness claims within those results; complete the declared Mage-VL/MOSS-VL comparison protocol for a selected model. After this bounded pilot, make an explicit decision to expand the candidate or replace the method. Implementation completion alone is not a paper result.

## Execution rules

- Do not reopen completed readout diagnostics, old-result reconstruction, repeated statistical replays, archive tables or privileged-oracle reviews as launch prerequisites.
- Reuse prepared TRAIN data and frozen visual features. Learned operator outputs, E/Q state used for training and LM prefixes remain attached to autograd; a separately fitted router or writer does not replace joint model training.
- Report progress by actual model implementation, QA updates, checkpoint, paired public QA, resource cost and paper section. Engineering check counts alone are not model progress.
- Local authoring remains source/doc-only: no local project imports, project tests, lint, model or media execution. Required execution checks run on A100 or hosted CI.
- Respect existing job ownership. Shared-GPU execution checks capacity rather than requiring idle cards and authorizes no interruption or alteration of unowned jobs.
