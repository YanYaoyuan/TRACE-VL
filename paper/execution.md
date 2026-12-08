# TRACE-VL model and paper execution

Updated8 December2026. The active objective is a jointly QA-trained video-understanding model with a defensible core structure, paired public evaluation and a paper grounded in measured behavior. The controlling scope is the [core plan](../docs/core_vlm/mainline.md).

## Current decision: train directly and evaluate during training

The owner explicitly requested long training without waiting for a512-dev screening experiment. The execution order is **finite TRAIN correctness admission → long paired restricted-QA-FA training → midpoint development snapshots → final complete evaluation**. Development accuracy is not an admission gate.

The completed r32 round trained both arms for1,024 updates on16,384 unique QA and evaluated3,035 OVO decisions per arm. Capacity scored53.3684%, Protected52.9098%, P−C−0.4586pp, paired95%source-cluster interval[−1.0888,+0.2090]. Forward declined2.2639pp, especiallyCRR−6.25pp. This does not establish an incremental Protected benefit. [Full results](../reports/protected-state-r32-20261208/RESULTS_20261208.md).

## New paired model

Both new arms remove historical visual K/V from all eight full-attention layers before the first question token, keeping the same two recent visual blocks and historical text/scaffolding. Original MRoPE and absolute Protected-state offsets are retained. NativeGDN, convolution and privateE/Q state remain intact. Each condition owns a fresh cache.

The Capacity/Protected pair starts from the same originalgrid256 parent, r32/alpha64 attention/GDN+MLP adapters and zero gates, with fresh optimizers. Current compatible split arithmetic remains identical in both arms. Trainables total61,194,336. Reuse the existing balanced16,384TRAIN and source-disjoint512dev, global16, seed17, cosine LM rate2e-5/gate rate2e-4,1,024 updates per arm. Cached differentiable QA uses B1/accumulation4/fourA100s at39GiB per process; HF gradient checkpointing is disabled because this path requires use_cache. Functional cache updates preserve the prefix gradient graph.

Two real TRAIN updates establish finite losses/gradients, actual LoRA/gate movement and recoverable checkpoint/optimizer state. These updates remain part of the formal schedule. No initial512-dev quality screen occurs. The arms then alternate paired256-update blocks, resuming exact optimizer/RNG and absolute QA schedule rather than resetting between blocks.

## Midpoint and final evaluation

At paired256/512/768 checkpoints, score the same preregistered128-dev subset, selected by ID hashes and mixture-family balance without answer inspection. Record raw greedy QA, option-normalizedNLL, answer/EOSNLL and actual KV/token/latency/memory. Compare Capacity/Protected at the same update, and include FullFA/DropOldVisualFA read conditions when supported by the pinned checkpoint-aware evaluator. The complete512-dev and final pairedOVO follow both1,024-update checkpoints. All required evaluator sources must exist and be pinned before a milestone invokes them.

Midpoint scores expose trends and failure modes; they do not authorize OVO-based checkpoint selection or changing layers/windows after viewing public answers. Default final checkpoint is1,024; engineering failures remain recoverable. Independent StreamingBench transfer is still required for broad streaming claims.

A higher relative P−C caused by collapsing Capacity is insufficient. Report absolute restricted-policy utility and the four-cell interaction, source/video-paired uncertainty, and reliably annotated history/perception strata. Missing evidence-dependence labels remain unknown. Full-history prefill, retained timestamps and indirect history inGDN/recentK/V prevent a constant-memory or E-only-history claim.

## Implementation and resource commitments

New implementation lives in main source with Git/config identities, not another copied model source tree. [Core module](../src/trace_vl/core_vlm/history_attention.py), [training config](../configs/core_vlm/history_channel_train_20261208.json) and [restriction protocol](../docs/core_vlm/history_channel_plan_20261208.md) define the work. Existing checkpoint compatibility sources stay immutable.

FourA100s execute models/tests/media. The authoring PC runs source editing and stdlib AST/JSON/hash checks only. Keep old runs, raw data and final predictions. New cache budget12GiB/reserve24GiB; retainCP2, all paired256-update milestones and the latest verified checkpoint, with a ledger for any older owned checkpoint removal. Never stop unowned jobs.

The paper must distinguish backbone/recipe capability from incremental architecture effect, and training convergence from QA benefit. ExtraE/Q computation and state are not matched by the Capacity gate and must be costed. Alarm heads, multi-timescaleGDN, dynamic token compression and proactiveRL are outside this round.
