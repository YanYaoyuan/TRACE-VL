# T1 causal visual memory: frozen pilot contract

Frozen on 2026-11-30. The deliverable is a video-QA checkpoint with **jointly trained LM LoRA and a causal visual compressor**. The qualification report and run controller record the exact input manifest, source exclusions, code hashes, model identity and output paths.

Results addendum: the three final128 checkpoints and five complete NExT-QA development arms are now audited. T1 has not beaten the matched controls or passed the frozen progression rule. The recipe below remains the original frozen protocol; [final_results.md](../../reports/t1-mainline-20261130/final_results.md) records outcomes and the separately prepared OVO follow-up.

## Architecture

Every question receives 32 distinct, chronological, causally observed frames: `--steps 16`, with two actual frames per visual block. The frozen Qwen vision tower produces dense spatial features. The first 14 blocks contribute **16 historical tokens each** through a 4×4 spatial pool. The final two blocks retain their **unchanged dense visual features and native M-RoPE coordinates**. Historical and recent tokens occupy one native prompt and one causal LM execution; text, timestamps and answer continuation retain their native coordinates.

T1, `CausalCorrespondenceMemoryPool`, maintains question-independent visual state with 16 regions and width 96. Current region queries attend over previous region states, align historical values across regions, and predict current appearance. Signed innovation conditions patch pooling and an output residual; a GRU updates the aligned visual state with elapsed time. Both the patch scorer and output projection start at zero, making initial emitted tokens exactly the fixed-pooling baseline. Answer loss trains these projections, the correspondence/innovation/state paths and LM LoRA. No state is detached within the supplied 16-block window. At least three historical blocks are required for the recurrent parameter paths to affect supervised outputs.

The state is **visual-compressor state**. Every question uses a fresh LM prefill with `cache=None, use_cache=False`. This pilot does not carry LM Gated DeltaNet/KV state across the full source, age dense LM KV into compressed slots, or perform full-source BPTT. Uniformly sampled, bounded replay is the declared training and evaluation scope. The last two module outputs are bypassed in packing so recent perception stays dense.

For a merged dense grid of H×W, the visual budget is `14 × 16 + 2 × H × W`; actual counts are logged. All arms use the same frame observations, prompt, coordinate selection and mixed token budget:

| Arm | Historical representation | LM training |
| --- | --- | --- |
| Plain | Fixed 4×4 mean pooling; `--temporal none` | LoRA |
| T0 | Existing ordinary causal temporal adapter; `--temporal causal` | LoRA + adapter |
| T1 | Correspondence, innovation and recurrent visual memory; `--temporal causal-memory` | LoRA + compressor |

Extra module parameters and FLOPs are reported; they are not claimed to be compute-matched. No retrieval head, auxiliary objective or separately trained gate is added.

## Training

| Setting | Frozen value |
| --- | --- |
| Initialization | Same original local Qwen3.5-4B weights; fresh, identical LM LoRA; no prior trained checkpoint |
| Observation | 32 actual frames, 16 two-frame blocks, pixels 65,536, native-index/FPS timestamps with actual-PTS causal selection |
| Packing | Grid 4×4 history; `--recent-dense-steps 2` |
| Distributed batch | 4 GPUs × microbatch 1 × accumulation 4 = 16 QA presentations/update |
| LoRA | Rank 8, alpha 16, dropout 0 |
| Optimizer | AdamW, learning rate 2e-5, weight decay 0; shared cosine schedule with 0.1 terminal multiplier; gradient clip 1 |
| Seed | 17 |
| Schedule | 128 updates; checkpoint every 32, plus any declared partial stop |
| Objective | Mean per-question gold answer-token CE including EOS; no preservation or other auxiliary loss |

The parent TRAIN manifest contains 39,997 MC rows and has SHA-256 `0494dd154d813ebaea11124a3a605e585d05715dcfecb5c7ec527f1e670c3a21`. Qualification must verify 32 distinct usable frames and the declared pool grid, keep the TRAIN/source boundary, and record every technical exclusion. No duplicate-frame padding, silent skip, held-out-label filtering or replacement of the declared source split is allowed. Root-owned qualification/controller files identify the resulting training population and held-out sources.

This fixed pilot consumes **2,048 QA presentations**, deterministically sampled from qualified TRAIN rows. It is not a full pass over all 40K rows. All arms consume the same realized IDs, LR schedule and answer/visual token budgets. A 64-frame run would be a separately identified experiment after capacity qualification; the frame count cannot change during checkpoint resume.

Dense frozen vision features and native prompt layouts may be shared across arms. The cache contains no trainable compressor outputs, LM states or detached LM prefixes. `recent_dense_steps` affects packing/run identity, and is deliberately excluded from the representation-independent dense vision-cache key.

## Evidence required from the actual run

Each committed checkpoint includes LoRA, `temporal.*` parameters, optimizer state, per-rank RNG state and file/parameter digests. Initialization records separate parameter-group digests/counts. Resume must satisfy the existing strict identity and checkpoint-integrity checks.

Per-update logs independently report:

- `lora_gradient_norm_after_clip` and `temporal_gradient_norm_after_clip` (also exposed as `lora_grad_norm` and `temporal_grad_norm`). Training rejects missing/nonfinite LoRA gradients and, for trainable temporal arms, missing/nonfinite module gradients.
- `lora_parameter_update_l2` and `temporal_parameter_update_l2`, measured from actual optimizer movement. Inner-module gradients may initially be zero while the zero-initialized output projections begin learning.
- `temporal_inner_gradient_norms_after_clip` for T1: separate FP32 scalar norms for `query.weight`, `key.weight`, `predict.weight`, `update.weight_hh` and `log_decay`. The four-GPU flow requires positive finite inner gradients at update 2, after the output projections have begun learning.
- `visual_tokens`, `dense_visual_tokens`, `historical_visual_tokens`, `recent_dense_steps_per_question`, realized question IDs, loss, LR, throughput and peak GPU memory.

The trained-module audit verifies that `temporal.up.weight` changed from zero. Full matched audits verify LoRA movement, real checkpoint coverage and identical realized data/token schedules. Run success means a real, recoverable joint checkpoint; it does not establish an accuracy gain. Public QA evaluation must load both LoRA and the visual module with the same mixed packing, save raw generated outputs, and distinguish bounded sampled development scores from official continuous-stream protocols. Existing repeatedly used OVO/NExT cohorts remain development evidence.

## Frozen vision causality: source audit

Read-only source inspection covered cached Transformers **5.20.0 and 5.20.2** implementations; no local model execution was performed. The A100 run must record its actual version and confirm the same implementation boundaries.

1. `Qwen3_5VisionPatchEmbed` uses Conv3d with matching kernel/stride `[temporal_patch_size, patch_size, patch_size]`. With the declared temporal patch size 2, each visual block mixes its own two frames, with no overlapping temporal convolution across blocks. The block becomes available at its second-frame/end timestamp.
2. `Qwen3_5VisionModel.forward` obtains boundaries from `get_vision_attention_seqlens(grid_thw, config)`. Its `merge_temporal=False` default repeats `H × W` once per temporal block, producing separate cumulative attention segments.
3. Although vision attention sets `is_causal=False`, non-Flash implementations explicitly split Q/K/V by those segment lengths, and Flash Attention receives those same `cu_seq_lens_q/k` boundaries. Bidirectional spatial attention therefore stays within a two-frame block; it does not attend over later blocks.
4. Vision patch merging and normalization act on local spatial groups/features. `encode_native` may batch all 16 temporal blocks in one vision call, but the inspected attention boundaries preserve block independence. Actual PTS/query-time validation remains authoritative for source causality.

Inspected symbols: `transformers/models/qwen3_5/modeling_qwen3_5.py` (`Qwen3_5VisionPatchEmbed`, `Qwen3_5VisionAttention`, `Qwen3_5VisionModel`) and `transformers/vision_utils.py` (`get_vision_cu_seqlens`, `get_vision_attention_seqlens`). If the installed A100 version changes temporal segmentation, qualification must stop before cached features or causal claims are reused.
