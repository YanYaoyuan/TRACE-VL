# Current core-model implementation contract

Updated5 December2026 after the user's mainline correction. This supersedes
the previous evidence-review-first schedule. The completed readout triad is a
closed diagnostic, not a prerequisite for implementing or training a model.

The deliverable is one QA-trained video-understanding architecture, its matched
baseline checkpoints, public QA results and a paper. Current full/grid models
are LM-LoRA native baselines with no active new core module. A new architecture
has not yet been selected or implemented; this document does not claim otherwise.

## Next implementation deliverable

1. Freeze one operator's input/output, forward computation, trainable parameters,
   objective and matched control. Prior-art differentiation proceeds alongside
   implementation. Do not rename archived CCM/T2 as a new contribution.
2. Implement a model factory and recoverable training/evaluation loading path.
   Reuse acquired VisualStep tokens/grid/frame_times and native answer CE. QA
   gradients must update both the operator and LM LoRA. Frozen visual features
   may be shared; learned outputs must stay on the training computation graph.
3. Create an explicit new release/training contract. The existing full-history
   helper intentionally permits LM LoRA only and must not silently authenticate
   added-module training. Preserve the native generation and position contract.
4. Run the necessary real-TRAIN short flow once, proving gradients, actual
   parameter movement and checkpoint recovery, then launch the matched pilot.
   Both arms share a compatible parent checkpoint, prepared TRAIN population,
   realized order, budget and selection rule. Deliver two final checkpoints.
5. Evaluate those models once under matched public QA protocols and record
   current perception, historical tasks and measured resources. Prepare
   independent transfer evaluation in parallel; write Methods and Results from
   the actual implementation and completed model comparison.

Existing qualified data, vision caches, DDP/checkpoint machinery and OVO adapters
are reusable. No new old-evidence/table/oracle study blocks these steps. A bounded
new diagnostic is appropriate only for a concrete implementation or model-choice
question. No training has been launched by this document.

The completed triad remains a design constraint: task-specific historical utility
and current-perception costs coexist, and HLD abstention is not localized-detail
recovery. These findings do not certify an architecture or originality. Preserve
all raw results and claim limits while moving the active work to model building.

Controlling scope: [model mainline](../docs/core_vlm/mainline.md) and
[paper execution](../paper/execution.md).
[Earlier triad decision brief](history-triad-decision-20261204.md) is archived.
