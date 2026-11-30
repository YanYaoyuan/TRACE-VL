# TRACE-VL mainline correction — 30 November 2026

The user identified a second drift from the agreed research goal. The authoritative goal remains [the core-model mainline](mainline.md): train the video-understanding VLM, test a core architectural improvement, and compare with Mage-VL/MOSS-VL under explicit public-benchmark protocols. Recent frozen-backbone routing diagnostics do not satisfy that goal.

## What counts as mainline work

Video features enter the language model; video-QA loss updates LM LoRA, and an architectural experiment must also update its added visual/temporal/memory component. A frozen vision encoder is compatible with this contract. A frozen VLM plus a separately trained answer/route head is a component diagnostic, not the model deliverable.

The main deliverable is one defined trainable model, its checkpoint, matched trained architecture controls and public video-QA results. The paper must describe that actual model. The proposed counterfactual writer and the recent utility routers are not selected as the main architecture. T1 is not yet locked, and must not be presented as implemented or validated.

## Existing trained assets to reuse

This is a saved-record inventory; current remote file existence and weight bytes have not been rechecked. `N` means `/nas-data/vlm/yyy/tracevl-runs`, and `D` means `/data/yyy/tracevl-runs`.

| Asset | Recorded checkpoint | Recorded training and input |
|---|---|---|
| C1 full visual | `N/core-qa-8c5e1b7-001/train/full/checkpoint-001000` | 1,000 updates; 16 frames, no experimental pooling; actual external inputs have 480–560 visual tokens. Training-QA count not located in the available local evidence. |
| Contemporary fixed grid | Same root, `train/grid/checkpoint-001000` | 1,000 updates; 16 frames, 160 pooled tokens. |
| Mixed Plain / ordinary temporal | `N/core-mixed-temporal-97272fb-001/train/{plain,temporal}/checkpoint-001000` | 4,000 MC QAs; 16 frames, 160 tokens; 1,000 updates per arm. |
| Expanded Plain / ordinary temporal | `N/core-scale20k-mb4-6001685-001/train/{plain,temporal}/checkpoint-002500` | 19,997 QAs / 13,162 videos; 16 frames, 160 tokens; 2,500 updates per arm. |
| Expanded 40K Plain / ordinary temporal | `N/core-scale40k-54e161a-001/train/{plain,temporal}/checkpoint-005000` | 39,997 QAs / 20,371 videos; 16 frames, 160 tokens; 5,000 updates per arm completed. |
| Plain / CausalPatchPool | `D/core-pool-2efc7cc-001/train/{plain,causal_pool}/checkpoint-002500` | 39,997 QAs; 16 frames, 128 tokens; 2,500 updates; QA trains LM LoRA and, for CausalPatchPool, the added pooler. |
| Independent StaticPatchPool | `D/core-static-pool-bfcc67d-001/train/static_pool/checkpoint-002500` | Matched 39,997-QA/16-frame/128-token run, 2,500 updates. |
| Reservoir / Window reader pilot | `D/endpoint-reader-pilot-798eee2-001/{reservoir,window40}/checkpoint-000064` | 64 sources / 317 native QAs; continuous video, pooled detached prefix; query-side LM LoRA updates. |
| Reservoir continuation | `D/reader-scale1024-89e1f30-001/train/checkpoint-000256` | Additional 1,024 sources / 5,082 QAs; same detached pooled-prefix reader flow. |

C1 already exists and must not be declared missing. It is also not a matched 40K full-visual control: no such trained arm was located in the saved evidence. The early full/grid external results use 16-frame observations, first-token option scoring and question-weighted aggregation; the recent four-frame raw-greedy task-macro scores cannot be directly ranked against them. Plain evaluated with dense tokens is still an adapter trained with pooling, not a full-visual-trained C1.

Evidence: [early transfer validation](transfer_validation_20261114.md), [40K training protocol](long_scale.md), [Causal/Static results](research_results_20261125.md), and local saved audits under `DOC/core-transfer-audit-20261115/` and `DOC/experiment-reviews/`.

## Work withdrawn from the queue

- No additional absolute/relative utility-router variants, entropy-rule tuning or standalone writer/readout probes.
- The proposed 128/32-video MC-router calibration preparation is unscheduled. Its guarded A100 commands were blocked before submission; no new remote root, files or processes were created. Local scripts remain available as unrun artifacts.
- Completed diagnostics and negative results remain archived. They are not deleted or promoted to model improvements.

## Mainline execution order

1. Reconcile the existing trained checkpoints, initialization, data, input budgets and evaluation contracts. Reuse completed training. Resolve the early C1 training-manifest metadata and the absence of a matched expanded full-visual arm before scheduling a repeat.
2. Define one model architecture and one executable joint-QA training configuration, with the ordinary LoRA and temporal controls fixed alongside it. Record actual sequence length, persistent-state lifecycle, which paths receive gradients and which boundaries detach history. No architecture gain may be attributed to changed data, loss, initialization or extra context without the corresponding controls.
3. Validate and run that model training on A100. Longer observations and preserved recent detail are design requirements informed by the diagnostics, not already validated architectural contributions. Profile 32/64-frame feasibility before locking the resource budget; a short-flow check is engineering work, not the scientific result.
4. Evaluate the trained model under the pinned public protocols. Preserve the strong original dense-recent baseline and matched trained controls. Complete OVO task coverage and StreamingBench; distinguish author-native Mage/MOSS references from controlled common-budget comparisons. Do not refit on public evaluation answers.
5. Write the paper around the trained architecture, matched improvements, limitations and reproducible public results. Keep the diagnostic ledger as supporting material rather than the paper's main contribution.

No new training has been launched by this correction. The next progress report must identify model/architecture, actual QA-trained checkpoint or training stage, matched comparison and public accuracy/cost. A route-head CE table or a test count does not substitute for those deliverables.
