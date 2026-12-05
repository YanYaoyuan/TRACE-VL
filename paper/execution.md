# TRACE-VL model and paper execution

5 December 2026. The user's correction controls this plan: deliver a video-understanding model with a new core operator trained jointly by QA loss, validate it through paired public QA, and write the paper around that implemented model.

The current full-history and fixed-grid native checkpoints are **LM-LoRA-only baselines**. A new trainable core architecture is still pending selection and implementation. The completed history triad is closed; it supplies design constraints and is **not a prerequisite queue to rerun**.

Controlling scope: [mainline](../docs/core_vlm/mainline.md) and [next-core brief](../reports/next-core-architecture-20261204.md). The previous execution document is preserved byte-for-byte in [execution history](execution_history_through_20261205.md); its historical queues are inactive.

## Active milestones

1. **Choose one operator and create its factory/contract.**
   State the actual new computation, module inputs/outputs, native insertion point, history/state and token budgets, initialization, trainable parameters, and checkpoint format. Architecture choice remains open until this specification exists. Use a new operator-aware training contract: the existing LoRA-only full-history contract cannot certify training of an added module. Renaming an archived control does not establish a new method.

2. **Integrate the operator with QA training.**
   QA answer loss must update both the added operator and LM LoRA in the same graph and optimizer schedule. A frozen vision encoder is allowed. Reuse the existing qualified TRAIN data, media index, dense feature cache and public-protocol adapters. Keep learned operator outputs and LM prefixes attached to autograd. The baseline and candidate start from the same parent checkpoint.

3. **Run one short real-TRAIN engineering admission.**
   On A100, verify finite nonzero QA gradients and actual optimizer movement separately for the operator and LoRA, the intended native packing, and a recoverable checkpoint containing model parameters, optimizer and RNG state. Fix concrete failures, then proceed directly to the paired training pilot. This admission introduces no public-quality claim.

4. **Train a bounded matched pair and deliver two final checkpoints.**
   Freeze the prepared TRAIN population, realized data order, seed, frame/token budgets, global batch, learning rate and update schedule before launch. Train the candidate and the plain native reference under that contract. Any extra tokens or computation are explicit. Save the operator and LoRA together; the deliverables are two completed, loadable final checkpoints and their actual QA-training records.

5. **Run one complete paired public-QA comparison.**
   Evaluate those two checkpoints with the same frozen public inputs, prompts, generation and scorer. Report all predefined task categories, paired uncertainty, actual prefix tokens, latency and memory. Preserve current-perception performance alongside historical/counting behavior. Prepare an independent public transfer evaluation in parallel; it must not delay implementing or training the candidate.

6. **Write the paper from the implemented model and paired results.**
   Methods must describe the operator that actually trained, its QA objective and its resource budget. Experiments must identify the final checkpoints, matched reference, public protocol and measured costs. Keep novelty and efficacy claims within those results; complete the declared Mage-VL/MOSS-VL comparison protocol for the selected model. After the bounded pilot, make one explicit decision to expand the candidate or replace the method using its frozen usefulness criterion.

## Execution rules

- Completed readout diagnostics, old-result reconstruction, repeated hash/statistical replays, archive tables and privileged-oracle reviews are not launch prerequisites for this mainline.
- Reuse prepared assets. Do not reopen dataset archaeology or separately fitted router/writer variants as substitutes for joint model training.
- Report progress by implemented module, actual QA updates, final checkpoint, paired public QA, resource cost and paper section. Engineering check counts alone are not model progress.
- Local authoring remains source/doc-only: no local project imports, project tests, lint, model or media execution. Run required execution checks on A100 or hosted CI.
- Respect existing job ownership and resource allocations. This plan authorizes no interruption or alteration of unowned GPU jobs.
