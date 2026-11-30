# T1 causal correspondence memory: prior-art and claim boundary

Date: 2026-11-30. Internal architecture decision note, not a public novelty claim.

## Locked experimental candidate

CausalCorrespondenceMemoryPool (CCM) is a trainable, query-independent visual compressor. Current visual regions attend the previous bounded regional state to transport historical features across spatial locations. The module predicts current appearance from the transported state, pools signed current-patch innovations, updates a regional recurrent state, and emits appearance-anchored historical tokens with a zero-initialized low-rank state/innovation residual. Unlike the existing CausalPatchPool, previous information can enter emitted token values and persist beyond one preceding block; CPP only uses the previous same-region mean to score current patches.

The latest two visual blocks remain dense. Historical compressed outputs and recent dense outputs enter one bounded LM prefix in chronological order. Historical outputs are computed once from information available at their arrival. The persistent visual compressor state is distinct from the LM's Gated DeltaNet state. The first implementation uses bounded-prefix replay/fresh LM prefill, not continuous LM-state backpropagation.

Train CCM and LM LoRA jointly using QA loss only. Keep data, initialization, schedule, recent/history layout, and token budget matched to plain pooling and the ordinary causal temporal adapter T0. No auxiliary prediction or reconstruction loss is part of this comparison.

## Closest verified overlap and proposed distinction

| Primary full paper | Overlap already established | Operational distinction being tested |
| --- | --- | --- |
| [WAT: Online Video Understanding Needs Watching Before Thinking](https://arxiv.org/html/2603.13412v1), especially III-B and III-C | High-fidelity recent memory, bounded historical memory, query-independent watching, query-triggered retrieval, and retrieval-alignment training. | CCM changes the visual representation during causal ingestion through learned spatial state transport and innovation; it does not make query-time top-k retrieval its architectural contribution. Recent/history separation is not new. |
| [SelectStream: What Should a Streaming Video Model Remember?](https://arxiv.org/html/2606.16353v1), especially its memory architecture and evidence interface | Directly visible current observations plus compact historical evidence, adaptive writing/consolidation, and question-conditioned historical reasoning. | CCM tests a particular recurrent visual compressor trained jointly with LM LoRA under matched QA supervision. Protected current perception and compact history alone do not distinguish it. |
| [DeltaS: Reading the Gated Linear Attention State for KV Cache Eviction in Streaming Video](https://arxiv.org/html/2609.27470v1), especially II and III | Question-blind retention from recurrent-state drift. Its related-work discussion also locates predictive surprise and recurrent-plus-explicit memory in earlier work. | CCM learns a visual state and changes emitted historical feature values; DeltaS reads pretrained recurrent-state changes for training-free KV retention. Prediction error, state change, and recurrence themselves are not novelty claims. |
| [Spool: Low-Latency Streaming Inference for Hybrid Vision-Language Models](https://arxiv.org/html/2611.23228), especially III | Explicit management of hybrid-model recurrent state when a serving window advances. | CCM's carried object is visual compressor state. Fresh bounded LM prefill does not implement Spool-style recurrent-cache lifecycle management or establish exact removal of all indirect historical influence. |
| [A Simple Baseline for Streaming Video Understanding / SimpleStream](https://arxiv.org/html/2604.02317) | A recent-frame-only VLM is a necessary strong control; additional historical context can impair current perception. | CCM must earn a historical-QA improvement while current perception is reported separately. Keeping recent observations dense is a control choice, not a standalone contribution. |

These distinctions describe the implementation, not an exhaustive proof of novelty. In particular, learned recurrence, content correspondence, predictive residuals, residual adapters, and joint QA training each have prior art. The exact combination still requires comparison against the closest learned visual-memory/compression methods before any paper claim.

## Required causal and training checks

- Future-frame perturbations must leave every already-emitted historical token unchanged. Question text and target evidence times must not enter visual state updates.
- The state is source-local, reset at source boundaries, and advanced once per actual incoming block. Replaying a query must not advance or mutate the ingestion state.
- Keep QA gradients through all state updates inside the declared training window; detach only at explicit truncated-BPTT boundaries. Zero-initialized output residuals can delay inner-path gradients until later optimizer updates, so one first-step gradient check is insufficient.
- Count both the bounded regional state and retained output-token bank. A fixed-size state alone does not make an uncapped output bank bounded.
- Preserve chronological token/timestamp alignment and compare identical recent/history layouts. Dense recent tokens do not by themselves guarantee unchanged perception after adding history and training LoRA.

## What not to claim

Do not claim the first streaming memory, the first protected-recent/two-rate design, the first question-blind writer, the first predictive or recurrent memory, or an established novel model. Do not equate persistent visual state with continuously carried LM state. Do not claim unlimited history, hours-long memory, full-prefix BPTT, exact hybrid-cache aging, or improved accuracy before the corresponding experiments exist.

The immediate claim boundary is narrower: a locked causal architecture candidate, trained end to end through bounded QA windows, whose incremental value must be demonstrated against matched plain and T0 controls. This note is not a benchmark result or a SOTA comparison.
