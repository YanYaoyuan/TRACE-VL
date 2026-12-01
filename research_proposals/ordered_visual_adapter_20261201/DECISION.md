# Next architecture decision — review draft, 1 December 2026

**Recommendation: replace the failed attention calibrator with one jointly trained, order-sensitive visual representation adapter before historical spatial pooling.** Compare it against an equally sized order-invariant adapter, using the same frozen native visual features and LM LoRA. This is a small, falsifiable successor to implement first; it is not a settled architecture or a novelty claim. Do not restart frozen-reader selectors, CausalPatchPool, retention writers, or the failed calibrator.

## Evidence and the unresolved representation question

The [current mainline](../../docs/core_vlm/mainline.md) trains the video VLM itself. Its executed path samples up to 128 actual causal frames, forms native two-frame visual blocks, pools historical blocks to 4×4 tokens, preserves two dense recent blocks, and jointly trains LM LoRA. The recent-only/full-history comparison supports useful historical visual input on the reused NExT development set; it does not establish continuous streaming memory.

The [completed calibration experiment](../../reports/native-calibration-20261201/COMPLETED_20261201.md) did not establish an architecture gain: continued F scored 82.74%/57.42% on NExT/OVO development, versus 82.80%/57.86% for conserved calibration. Both predeclared primary NLL intervals crossed zero. The calibrator changes native attention weights at fixed values/positions; its [implementation](../../src/trace_vl/core_vlm/conditional_calibration.py) cannot create a new visual value representation or restore distinctions already lost upstream.

The open hypothesis is therefore specific: **could a QA-trained representation of ordered visual change survive the existing 16-token historical compression better than an equally sized appearance adapter?** Calibration failure does not prove that pooling is the bottleneck. Native Qwen already combines two frames in its visual patch embedding and may already represent motion; the [native encoder](../../src/trace_vl/core_vlm/native.py) also preserves a token sequence across blocks. We have not measured that these representations lack temporal information. A positive matched training comparison is required.

## Choose the cached-feature candidate first

| Candidate | Concrete change | Principal cost / limit | Decision |
|---|---|---|---|
| Dense merged-feature adapter | Learn ordered changes between consecutive native blocks **before** 4×4 history pooling; recent blocks stay native | Frozen tower features can be reused. Cannot recover information already discarded inside the tower; fixed spatial correspondence is vulnerable to camera motion | **First implementation**, because it changes the values reaching the VLM while retaining the current media cache and token budget |
| Antisymmetric temporal patch-embedding adapter | Add a rank-8 update with opposite weights on the two real frames of each native tubelet; compare with a same-rank symmetric update | Existing native temporal weights already encode frame order. Training this adapter requires gradients through the frozen vision tower, invalidates detached final-feature reuse, and has unmeasured four-card memory/throughput | Reserve candidate. Promote only if the feature-level comparison and clean generalization evidence justify a pre-tower intervention; do not assume it is needed |

The first candidate has no patch-selection scores, learned eviction, external bank, attention-weight recalibration, GRU state, or question-conditioned selection. It learns the **emitted historical visual values** using the answer loss, rather than changing which old frames are read.

Let `X_t` be the dense merged native features of completed two-frame block `t`, at each spatial location. For historical blocks with a real predecessor, define:

```
T (ordered):   u_t = (X_t - X_(t-1)) / sqrt(2)
S (symmetric): u_t = (X_t + X_(t-1)) / sqrt(2)
Y_t = X_t + B GELU(A RMSNorm(u_t))
history_t = existing_grid4x4_pool(Y_t)
```

Use rank 32, bias-free `A: D→32` and `B: 32→D`, and nonlearned RMS normalization with a fixed epsilon. Set `B=0` and use identical random `A` initialization in both arms. Apply no residual where no real predecessor exists. The two recent blocks bypass this adapter in both arms. Keep original block timestamps/RoPE coordinates, full native prompt wrappers, and original output token counts. Every input pair must already be fully observed. Do not detach this module’s output or cache its trained output as frozen features.

T and S have identical active trainable parameter counts (`64D`), tensor shapes, matrix multiplications, normalization, backward graph, and emitted tokens; only the fixed sum/difference operation differs. S is an appearance-adaptation control, **not a no-temporal-context control**: it sees the same two blocks but its new branch is invariant to their exchange. The surrounding native model remains order-sensitive in both arms. Zero-initialized `B` means its gradient appears first; verify subsequent nonzero updates to `A` on real TRAIN examples rather than treating a one-step zero gradient as failure.

This local same-location difference is not optical flow, object tracking, or proof of long-term reasoning. It may emphasize nuisance changes. Its merit must come from QA and cross-source generalization under compression, not a visually appealing residual or an attention plot.

## Matched training comparison

Freeze the run contract before code execution. Train **contemporaneous F, T and S** from the same authenticated completed continued-F checkpoint, using fresh optimizers, the same LM LoRA initialization/target layers, data order, actual frame indices, decoded RGB, frozen native dense features, 4×4 historical pooling, two dense recent blocks, native prompts, QA loss/EOS, optimizer schedule, batch/accumulation, and final-step checkpoint rule. F trains LM LoRA without the new adapter. Keep the new-parameter learning rate identical across T/S and specify it before the run. A single source-seeded order and training seed is an engineering pilot; it is not a seed-stability result.

Use the existing authenticated balanced 4,096-QA/source curriculum for one fixed 256-update, 4,096-presentation comparison **per arm**. This curriculum and the 1,744/674 development cohorts have already been used: another pass is permissible as a **development decision**, not fresh generalization evidence. No new examples, longer prefixes, extra teacher loss, or additional tokens may be assigned to T alone. The archived continued-F result is context, not a substitute for the contemporaneous F arm: T could beat S while both hurt F.

T/S must have equal **analytical forward/backward operation counts and optimizer updates**, not merely similar wall time. F uses a cheaper native graph; record this compute difference instead of claiming all three are compute matched. All three share data, tokens and updates. Record measured GPU hours, peak memory, batch padding and end-to-end throughput separately. Admit all on the same backend and four-card placement. A memory failure is not permission to reduce frames for one arm. Any common budget change creates a new frozen contract for all.

Before expansion, qualify a larger existing-data training manifest with source-level separation from held-out validation and benchmark sources. Its actual available count must be measured; do not label an unverified 32k/100k target as ready. For a scale comparison, both T/S receive that exact manifest, token cap, operation budget, schedule and seed set. Expansion is a trained-model experiment, not another frozen-reader audit.

## Stop / continue rules to freeze with the run

These are proposed operational thresholds, not claims about what is statistically detectable or publishable. Freeze them in machine-readable configuration before reading candidate outcomes.

1. **Engineering admission:** demonstrate real QA gradients and changes in LM LoRA and the visual adapter, finite loss, zero-residual starting parity, checkpoint round-trip parity, and shared native frame/token audits. Admit the exact T/S compute graph; no benchmark scores are needed at this step.
2. **Development progression:** primary comparisons are T minus F **and** T minus S on the fixed NExT cohort: both option-normalized gold NLL source-cluster paired 95% intervals must lie wholly below zero, and strict QA accuracy **T minus contemporaneous F** must improve by at least **1 percentage point**. Co-report both accuracy intervals and all OVO available BT/RT task macros. A point gain with an interval crossing zero is inconclusive, not equivalence; do not expand on that evidence alone or repeatedly retune this cohort. The 1-point threshold expresses the minimum practical value of the added path, not a “qualitative breakthrough” requirement.
3. **Perception cost:** propose a **1-point** maximum acceptable drop on the fixed OVO current-perception/RT macro against **both F and S**. Require both paired lower confidence bounds to exceed −1 point before claiming retention. If an interval is too wide, retention is unestablished. Freeze the exact task aggregation and source-cluster bootstrap before training.
4. **Generalization and paper decision:** a successful development pilot triggers matched larger training and **three paired training seeds**, followed by admitted public-protocol evaluation and an independently held-out source-disjoint cohort. Report paired T−S effects/intervals for the pinned OVO full macro over its original BT/RT/FAR categories and StreamingBench’s official aggregate/task breakdown; never renormalize missing tasks. These complete public sets may include sources from reused development subsets: preserve the official denominator and disclose that exposure rather than calling the entire release untouched. A paper-level architecture claim needs a positive preregistered official primary effect with an interval excluding zero, designated perception guardrails satisfied, and corroboration on the independently held-out cohort. Freeze the public primary aggregate and held-out-source manifest before candidate scores. Report seed means and source-cluster uncertainty separately; three seeds alone do not precisely estimate training-randomness uncertainty.
5. **Stop:** if T loses to S, fails the frozen development progression, fails a perception guardrail, or fails to transfer on the admitted untouched primary benchmark, retire this representation variant. Do not rescue it by switching headlines to NLL/accuracy, a favorable seed/task, or a new threshold after observing outcomes. An interval too wide for a decision permits one prospectively planned increase in independent evaluation sources, if available; it does not justify more training variants on the same development answers.

Official OVO source/clip qualification and runner admission can proceed in parallel with implementation. Their completion establishes input/protocol correctness, not method quality. The existing 674-question OVO development result remains separate from all 3,035 pinned release decisions. This draft changes neither `mainline.md` nor any model source and launches no training or tests.
