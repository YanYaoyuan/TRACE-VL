# TRACE-VL research review: completed experiments and current hypotheses

**Reviewed on 14 December 2026 (Asia/Shanghai).** This is a review packet for the work through the completed learned-writer evaluation, rather than a method-promotion or scale-up claim. The A100 check at **13:59:50 on 14 December** confirms that the tracked evaluation finished successfully at **21:46:16 on 9 December**. The earlier “waiting for a free GPU” snapshot is historical.

## Read this first

- Keeping more historical information has helped specific development tasks, with additional tokens and computation. Those gains are evidence for the problem, not gains attributable to E/Q or the new writer.
- The E/Q pilot, its larger r32 run, and the restricted-history follow-up have not established a stable architecture advantage.
- The new query-blind writers were **actually trained and evaluated**. Mean and upper-tail writers each completed 256 updates; both then completed all 512 development questions. Neither beat the unchanged grid4 baseline. The upper-tail arm also has a negative secondary accuracy interval.
- The completed writer experiment is supervised utility fitting followed by **frozen-reader inference**. Joint QA adaptation of the new compressor has not been run. The proposed global QA tail-risk objective has not been optimized.
- No new training or model inference was started to prepare this review. Current work is a completed-results/code review. Independent StreamingBench transfer, a persistent bounded-memory streaming system, and the three-class JEV alert head remain outstanding.

For a short review, read Sections 2–5 and the questions in Section 8. The [complete learned-QA report](../../reports/research-review-20261214/learned-qa-report.json) and [fresh A100 snapshot](../../reports/research-review-20261214/a100-status-snapshot.json) contain the corresponding machine-readable evidence.

## 1. Mainline and scope

The project goal remains a trained video-understanding model for inspection: use earlier observations when answering, preserve current perception, expose traceable evidence, and eventually support normal/abnormal/danger decisions. Generic video QA is the current model-development setting; it is not a property-site deployment evaluation.

The recent sequence has been:

1. Establish whether historical context and representation fidelity are useful to an existing reader.
2. Implement E/Q/S protected-state readout inside the hybrid Qwen3.5-4B backbone; train against a parameter-matched Capacity control.
3. Expand matched training, then restrict the direct old-visual Full-Attention channel to test whether E/Q compensates.
4. Keep the common reader fixed and test spatial compression at a matched visual-token budget.
5. Generate real TRAIN counterfactual task-utility labels; train matched mean/tail writers; connect the resulting checkpoints to native QA packing and evaluate them completely.

Steps 1–5 now have completed results at their stated scope. The next decision is how to revise or adapt the trained compression method; simply repeating either unsuccessful recipe at larger scale is not justified by these results.

## 2. What remains positive evidence

These comparisons establish useful historical-input headroom, with explicit costs and development exposure.

| Comparison | Completed result | Scope and cost |
|---|---|---|
| NExT-QA historical path F vs recent path R | 82.053% vs 71.789%; **+10.264 pp**, paired 95% CI [8.129, 12.633] | 1,744 reused-development questions. Same initialization/order/update recipe, but F reads more historical tokens. Training used 4,096 presentations from 2,418 distinct QA, not 4,096 distinct QA. Neither trained arm beat its initializer on overall OVO transfer. |
| Same-weight, same-128-frame native history vs grid4 | 83.833% vs 80.167%; **+3.667 pp** [1.500, 6.000] | 600 NExT-QA questions / 300 sources. Approximately **2.72× prefix tokens and 1.77× LM generation time**. |
| OVO REC full history vs recent-only | 39.97% vs 15.47%; **+24.50 pp** [18.70, 31.09] | Same checkpoint; **REC subtask**, not overall OVO. More historical tokens/compute. |
| OVO REC full history vs compressed history | **+4.58 pp** [0.45, 8.77] | Same sampled observations/checkpoint; approximately **2.68× prefix tokens**. This does not identify which localized detail caused a changed answer. |

These effects are not additive and are not equal-compute architecture improvements. They do not establish generalization to property inspection or continuous streaming memory.

Evidence: [native-path comparison](../../reports/native-path-20261201/COMPLETED_20261201.md), [input-budget comparison](../../reports/f-input-budget-20261202/COMPLETED_20261202.md), [OVO history triad](../../reports/official-history-triad-20261204/COMPLETED_20261205.md).

## 3. Completed E/Q/S experiments

### Implemented mechanism

The protected prototype modifies GDN readout at zero-indexed layers 24–26. E is independently accumulated from shared projected prefix features; it is not a bitwise copy of native S. During QA, E values are read-only but remain autograd-connected, Q starts at zero and receives question/answer writes, and native S/convolution state continue. A zero-initialized dynamic residual gate mixes the protected and native readouts. Capacity has a matched dynamic scaling control without E/Q.

In the restricted-history run, both arms first prefill the complete visual prefix. Before question tokens, all eight Full-Attention layers delete old visual KV while retaining the recent two visual steps, nonvisual KV, native recurrent/convolution state, and absolute positions. This removes a direct visual-reading path; it does **not** remove every indirect historical channel or create a persistent constant-memory stream.

### Full results

OVO scores below are the pinned task/category macro, not a simple average over decisions. Effects are Protected minus Capacity. Each arm completed all 3,035 decisions; intervals are paired source-byte-cluster 95% intervals.

| Experiment | Training budget per arm | Capacity | Protected | Difference, pp [95% CI] |
|---|---|---:|---:|---|
| r8 pilot, 5 Dec | 4,096 presentations; 256 updates | 52.172% | 52.594% | +0.421 [−0.16, +1.00] |
| r32 expansion, 7–8 Dec | 16,384 unique QA; 1,024 updates | 53.368% | 52.910% | −0.459 [−1.089, +0.209] |
| Restricted-history training, completed 9 Dec | 16,384 unique QA; 1,024 updates | 51.171% | 50.736% | −0.436 [−1.161, +0.302] |

The r32 recipe has approximately **61.19M trainable parameters**, rank32/alpha64 plus MLP LoRA, four A100s, global batch16, and a 39GiB per-process training ceiling. Its qualified TRAIN manifest contains 8,192 general-video and 8,192 NExT-QA temporal questions. This count is QA records, not videos or inspection sites. Cross-row changes in data, parameters and optimization budget prevent a one-factor interpretation of the table.

The restricted-history run also completed the same-weight four-cell evaluation on **512 QA / 404 source groups**:

| Final checkpoint | FullFA source-weighted accuracy | Restricted old-visual FA accuracy |
|---|---:|---:|
| Capacity | 90.470% | 87.500% |
| Protected | 90.470% | 87.624% |

Restricted P−C is **+0.124 pp [−1.485, +1.733]**. Its primary NLL benefit, C−P, is **−0.001462 [−0.013087, +0.010272]**. Both checkpoints lose approximately three accuracy points when direct old-visual FA is restricted; E/Q has not demonstrated compensation.

Do not hide the r32 regression distribution: Forward is −2.264 pp [−3.518, −0.894], including CRR −6.25 pp [−8.773, −3.030]. Seven positive task point estimates are not seven established improvements. HLD includes correct abstention and does not by itself demonstrate recovered historical detail.

Evidence: [r8](../../reports/protected-state-core-20261205/RESULTS_20261205.md), [r32](../../reports/protected-state-r32-20261208/RESULTS_20261208.md), [restricted-history summary](../../reports/history-channel-training-20261209/summary.json), [complete four-cell report](../../reports/history-channel-training-20261209/final-dev-report.json).

**Disposition:** retain the checkpoints and stronger controls; do not repeat the same E/Q scale-up as if a method gain had been established.

## 4. Current compression candidate: what was actually trained

### Inference architecture

The spatial pilot uses the **common original grid256 parent**, with its function-preserving r8→r32 migration and zero-initialized additions. It does not substitute the later E/Q checkpoints in Section 3. The reader and vision producer are frozen, no E/Q branch is used, and QA explicitly uses **FullFA**.

- Same causal sampling policy, up to 128 chronological frames / 64 paired visual steps, and the same native features/positions.
- Each old block emits **16 tokens**: four 2×2 coverage means and twelve original native patches, at most one selected patch per grid4 cell, excluding anchor coordinates.
- The recent two blocks stay native dense. Nonvisual tokens, original MRoPE coordinates and chronological/raster ordering are retained.
- A native block already containing 16 tokens is an exact identity fallback.
- At inference the writer sees visual tokens and grid geometry only: **no actual question, answer, timestamp, age, future frame or recurrent-state input**.

```mermaid
flowchart LR
  V[Observed native visual features] --> W[Frozen learned utility writer]
  V --> C[4 coverage anchors plus 12 native details]
  W --> C
  C --> R[Same frozen QA reader with FullFA]
  Q[Current question] --> R
  R --> A[Unforced greedy answer]
```

The writer is an authenticated **external frozen component** at QA time. It is not registered as a QA-trainable submodule. Hard top-k supplies no QA gradient to its scores.

### Executed training objective

For TRAIN question q and one old-step spatial region c, the frozen full-native teacher supplies the signed utility:

`U(q,c) = gold-answer/EOS NLL(region removed) − gold-answer/EOS NLL(full-native reference)`

Removal can help, so negative utilities are preserved. Within an identical observed prefix, targets are either the mean utility or the **exact fractional upper half** across its two or three natural questions. A normalized visual scorer fits these targets with **supervised Huber loss**. It predicts native scores; the training loss uses their region means.

This is different from the prospective global objective `QA CE + λ × upper-tail student-versus-teacher excess`. That global QA objective has **not** been executed. The labels are QA-dependent during TRAIN; the deployed selection is question-blind.

### Completed pilot exposure

| Item | Actual exposure |
|---|---|
| Sources / exact observed prefixes | 32 / 32; prospectively selected, no correctness filter |
| Natural TRAIN questions | 83; all two or three questions in each selected group |
| Labeled old steps | 64 total; fixed first/last old step per observation |
| Unlabeled historical steps in these prefixes | 1,920 |
| Teacher labels | 2,656 region-removal NLLs + 83 full-native references |
| Writer parameters | 333,313 per arm |
| Optimization | 256 updates each; batch four observations; Adam 1e−3; seed17 |
| Matching | Same initialization, actual group order, recipe and label manifest |

Exact source bytes, cutoff, frame indices/times, grids, dense feature tensors and producer identity are checked across questions sharing an observation. TRAIN/dev source bytes are disjoint. The larger metadata inventory of 2,904 repeated groups / 7,605 questions was **not** all used or fully feature-bound in this pilot.

The two trained parameter hashes differ and actual checkpoint loading passed. Low training loss is a fitting check, not evidence of QA benefit.

Evidence: [writer/control receipts](../../reports/detail-budget-20261209/complete-screen-and-writer.json), [actual checkpoint load/admission](../../reports/detail-budget-20261209/learned-adapter-admission.json).

## 5. Complete matched-budget QA results, including the newly collected report

All arms below use the same 512-question development population and 404 source groups. Accuracy averages questions within source, then weights sources equally. Random-detail seeds17/23/41 are averaged within question first; they are not independent training seeds.

| Compression | Reader | Accuracy | Difference from grid4, pp [paired 95% CI] | Gold-option NLL ↓ |
|---|---|---:|---|---:|
| grid4 mean16 | Frozen common parent | **89.480%** | reference | **0.313922** |
| coverage4 + random detail12 | Same reader | 88.573% | −0.908 [−2.682, +0.908] | 0.360449 |
| coverage4 + residual detail12 | Same reader | 87.995% | −1.485 [−3.713, +0.869] | 0.359494 |
| coverage4 + trained mean-utility detail12 | Same reader | **88.366%** | **−1.114 [−3.218, +1.114]** | **0.356937** |
| coverage4 + trained upper-tail detail12 | Same reader | **87.376%** | **−2.104 [−4.084, −0.248]** | **0.355599** |

Mechanical rows and learned rows come from separately completed jobs sharing the unchanged grid4 baseline. The mechanical report has 2,560 units. The learned report checks three complete 512 populations: 1,024 newly generated learned-arm units and 512 unchanged baseline units. Both learned arms have 512/512 files and complete receipts; parser validity is 100%.

The predeclared learned comparison's primary metric is **gold-option NLL**. Reported benefits below are baseline NLL minus candidate NLL, so positive is better:

| Contrast | Primary NLL benefit [paired 95% CI] |
|---|---|
| Mean vs grid4 | −0.043015 [−0.099305, +0.011714] |
| Upper-tail vs grid4 | −0.041677 [−0.086734, +0.001276] |
| Upper-tail vs mean | +0.001339 [−0.045193, +0.045636] |

Neither learned writer establishes a benefit on the primary metric. The upper-tail accuracy decline is a **secondary, pointwise, multiplicity-unadjusted regression signal**; it should remain visible, without being promoted to a corrected confirmatory claim. Crossing zero elsewhere does not prove equivalence, and this frozen-reader result does not rule out improvement after an appropriate matched QA adaptation experiment.

### Cost and execution

Actual visual token counts match per question: mean **1,122.375**, range **1,112–1,132**, across grid4/mean/tail. Learned-arm peak allocated memory is approximately **9.30GiB**. Recorded mean raw greedy times are about 0.963s/0.969s for mean/tail versus 1.196s for grid4, but the baseline and learned runs have different shared-resource/cache conditions. **These timings do not establish a speedup.** Teacher label generation and feature preparation are additional costs, not free inference work.

The queue recovered from an initial resource preflight without starting QA, subsequently ran both arms on GPUs2/3, and completed at **9 December 21:46:16**. The 14 December live check confirms completion; no new model job is active in this tracked queue. Its historical GPU wait should not be presented as the current status.

Evidence: [mechanical report and writer receipts](../../reports/detail-budget-20261209/complete-screen-and-writer.json), [byte-preserved learned report](../../reports/research-review-20261214/learned-qa-report.json), [complete status](../../reports/research-review-20261214/learned-qa-status.json), [actual TRAIN QA smoke](../../reports/research-review-20261214/learned-qa-smoke.json), [14 December capture](../../reports/research-review-20261214/a100-status-snapshot.json).

## 6. Implementation and reproducibility navigation

| Review area | Entry points |
|---|---|
| Fixed-budget random/residual controls and original coordinates | [detail_budget.py](../../src/trace_vl/core_vlm/detail_budget.py), [detail_budget_native.py](../../src/trace_vl/core_vlm/detail_budget_native.py) |
| Full-native reference and old-region intervention | [detail_counterfactual.py](../../src/trace_vl/core_vlm/detail_counterfactual.py), [generate_detail_writer_labels.py](../../scripts/generate_detail_writer_labels.py) |
| Mean/tail target, visual scorer, optimizer and exact resume | [detail_writer.py](../../src/trace_vl/core_vlm/detail_writer.py), [train_detail_writer.py](../../scripts/train_detail_writer.py) |
| Actual trained checkpoint and model connection | [learned_detail_budget.py](../../src/trace_vl/core_vlm/learned_detail_budget.py) |
| Complete-only QA scoring and source bootstrap | [evaluate_learned_detail.py](../../scripts/evaluate_learned_detail.py) |
| GPU queue, deadlines and owned-child cleanup | [supervise_learned_detail.py](../../scripts/supervise_learned_detail.py) |
| Frozen mechanical / writer / learned-QA recipes | [screen](../../configs/core_vlm/detail_budget_screen_20261209.json), [writer](../../configs/core_vlm/detail_writer_pilot_20261209.json), [learned QA](../../configs/core_vlm/learned_detail_eval_20261209.json) |

Implementation milestones: `46b4215` controls; `e63b430` supervised writer/region intervention; `1aec837` real-label/training queue; `d81c510` learned native packing; `c3d4e80` complete learned-QA flow; source at review baseline `32614bf`.

Original checkpoints authenticate source bytes, including writer/trainer files. This review **does not edit pinned Python, executed experiment configs, old outputs, model weights or videos**. Some historical code comments describe the state when a component was first written; this dated review and the completion receipts define its present implementation status.

Historical A100 admission covers 112 targeted checks across controls, label generation, optimizer/RNG resume, model packing, complete-only statistics and process/resource scheduling, plus real TRAIN QA smoke and actual checkpoint loads. This is not a fresh full-suite/hosted-CI assertion for this documentation PR. Full per-question records and training/media artifacts remain on A100; aggregate JSON alone cannot rerun visual inference.

For this review, a [separate stdlib/NumPy reducer](../../reports/research-review-20261214/verify_learned_qa.py) ran on A100 with GPUs disabled and no project/Torch imports. It checked all **1,536 saved prediction units** and reproduced **133 numeric values** covering source means, contrasts, paired intervals and resource summaries with **zero discrepancy** (tolerance 1e−12). It also checked recorded writer/checkpoint file identities, baseline bytes, strict response parsing, and paired prefix/token metadata; originals were reread unchanged. This is an independent saved-output audit, not a rerun of media encoding, logits, or tensor parameter fingerprinting. See the [verification receipt](../../reports/research-review-20261214/independent-verification.json).

With access to the preserved A100 run, reproduce that audit using:

```bash
CUDA_VISIBLE_DEVICES='' /data/yyy/TRACE-VL/.venv/bin/python -B \
  reports/research-review-20261214/verify_learned_qa.py \
  --root /data/yyy/tracevl-runs/learned-detail-eval-20261209-001 \
  --out /tmp/trace-learned-qa-review-verification-fresh.json
```

The output path must be fresh. The required private prediction/checkpoint records are not bundled with this PR.

## 7. Interpretation boundaries and proposed extensions

- **Identifiability:** supervision fits region-mean utility, while inference chooses the highest-scoring individual patch in a cell. Region utility does not uniquely identify a patch ranking.
- **Target quality:** only two or three natural questions describe each observed prefix. Top-half targets are coarse, can emphasize annotation noise, and are not broad coverage of unknown future queries.
- **Coverage:** two of approximately 62 old steps are labeled per source. Most old steps were not directly supervised, and raw video omitted by the sampler cannot be recovered by token selection.
- **Reader adaptation:** changing historical means into selected native patches changes the input distribution. The completed reader was frozen. A future controlled adaptation should compare trained random/spread/grid readers, mean utility and tail utility with matched exposures and initialization.
- **FA policy:** the old history-channel trainer defaults to `drop_old_visual`; this spatial pilot deliberately uses explicit `full`. Reusing that trainer without an explicit choice would mix mechanisms.
- **Generalization:** one training seed; reused development cohorts; development-exposed OVO; no independent StreamingBench result. OVO macros and source-weighted dev accuracy cannot be interchanged. OVO reports retain `official_ready: false`; no leaderboard submission is claimed. Saved source/known byte clusters do not certify common-origin independence or foundation-pretraining cleanliness.
- **Memory/system scope:** fresh QA caches, retained nonvisual KV and finite sampled prefixes do not establish a bounded persistent stream. External video archives/Harness integration remain a separate application layer.
- **JEV alert head:** normal/abnormal/danger candidate scoring with a retained text path is a design proposal. No implementation, risk labels, training, calibration, alert accuracy or site deployment is included in these results.
- **Novelty:** generic retrieval, reconstruction saliency, counterfactual supervision and CVaR are not sufficient novelty claims. Existing near-neighbor notes are recorded in the [research candidate](../../configs/core_vlm/detail_budget_research_20261209.json); literature coverage is not a priority claim.

## 8. Questions for colleagues and the next decision

Please review the following before allocating another large training run:

1. **Should region-removal targets be retained or changed?** Is a stable region-to-patch learning target available, or should the representation be selected/combined at region level to match the supervision?
2. **Is there a credible tail-risk comparison with two or three questions?** What would distinguish rare useful evidence from label noise, and what held-out source/question-family test would measure it?
3. **Is matched reader adaptation the right next experiment?** If so, freeze a bounded recipe, initialize all readers identically, choose FullFA/restricted FA explicitly, and include a trained random/spread or grid control. Do not compare a newly adapted candidate to a frozen baseline.
4. **What observation budget is worth paying?** The dense-history results already demonstrate useful information with higher cost. Compare quality/cost curves rather than assuming every useful improvement must be free.
5. **What would justify scaling and a paper claim?** Require completed QA gains against matched controls, perception/cost reporting, further training seeds after a useful pilot, and independently qualified official-protocol transfer. Keep the alert head separate until labels and evaluation exist.

The current evidence supports preserving strong baselines and revising the method or its training alignment. It does not support presenting E/Q, residual-detail selection or the present tail writer as an established improvement. This PR intentionally closes the previously pending QA result before asking for further research decisions.
