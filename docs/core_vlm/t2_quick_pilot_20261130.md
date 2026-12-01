# T2 quick trial: 128 actual frames, full-prefix labels preserved

Recovery execution plan: 2026-12-01, attempt 002. The scientific comparison remains fixed: all 2,418 eligible TRAIN QAs on 833 videos, three arms, common authenticated Plain128 initialization, 128 actual frames and final 256 updates. Each arm receives 4,096 presentations with 1,678 repeats (about 1.7 passes), not4,096unique QAs.

Reconnection confirmed that attempt 001 passed all three real four-rank two-update flows and four native parity checks. Its main pair run reached 8 updates, then failed timestamp-wrapper validation: 50.05 s reconstructed as 50.1 while the native processor emitted 50.0. No scheduled main-training checkpoint existed yet because saving was every 64 updates. Attempt 001 is preserved. All three arms restart fresh under /data/yyy/tracevl-runs/t2-quick-20261130-002 with the corrected parser and new A100 qualification; no partial architecture-effect score is used.

The recovery changes engineering only: save every 16 updates, four decode workers, accumulation prefetch, shared 001 frozen visual caches, and reuse of the completed 460-video metadata index after its hash is verified. The run-root summarizer and evaluator contracts are included in the new frozen release. After CPU contracts/lint, the A100 tokenizer-only audit_cached_wrappers.py checks the existing real 128-frame flow/train layouts against the corrected wrapper parser before TRAIN qualification or GPU work, writing cached-wrapper-audit.json. Actual 002 launch and completion are still pending runtime receipts. The older [connection handoff](../../reports/t2-quick-20261130/CONNECTION_STOP.md) remains a historical snapshot. Machine-readable choices are in ../../reports/t2-quick-20261130/protocol.json.

## Purpose and claim boundary

Confirmed002 startup:92A100CPU contracts and Ruff passed; the tokenizer-only regression checked133cached observations/411native layouts successfully. The corrected four-GPU verification queue is launched. See[recovery evidence](../../reports/t2-quick-20261130/RECOVERY_20261201.md). No T2 quality score is yet established.

Run one small three-arm comparison of the new decoder history reader: S (independent unary reads), U (marginal-product values with joint addressing), and P (joint pair-value expectation). P−U isolates correlated value interaction, not the entire benefit of pair addressing. P−S provides the ordinary-reader reference; disclose real active parameter counts, since only U/P are guaranteed exactly matched.

This is a **128-real-frame offline architecture pilot**, not another 32-frame accuracy run. The 128 frames uniformly cover the complete declared source/query prefix. They are physically distinct, chronological observations; they are not claimed to be a 2fps continuous stream or persistent LM state. There are 64 native two-frame blocks: 62 historical 4×4 blocks plus two dense recent blocks. The latest four sampled frames may be far apart in a long video; do not call them a two-second recent window.

Root explicitly chose full-prefix uniform sampling to preserve annotation meaning. Existing whole-video answers cannot silently become labels for only the last 64 seconds. Actual fixed-rate128/256-frame continuous tests remain a separate later protocol.

## Reusable assets, verified from existing repository records

- Base model: /data/yyy/tracevl-data/core-pool-probe-2efc7cc/model.
- Original TRAIN: /data/yyy/tracevl-data/core-scale40k-54e161a/manifest.jsonl, SHA256 0494dd154d813ebaea11124a3a605e585d05715dcfecb5c7ec527f1e670c3a21. Audited T1 records report39,997 TRAIN QAs / 20,371 videos. These are not verified counts of long or memory-dependent QAs.
- Reusable cheap metadata: /data/yyy/tracevl-runs/t1-mainline-20261130-001/qualification-probes.json. Container duration/frame counts screen candidates; they do not certify PTS or128-frame decodability.
- Common initialization: authenticated Plain checkpoint /data/yyy/tracevl-runs/t1-mainline-20261130-001/train/plain/checkpoint-000128. All S/U/P load its same LoRA, then receive fresh readers and fresh optimizers. It previously saw2,048 QAs with mixed historical/current prefixes; moving history to adapters changes the interface equally in all arms. Its parameters and run ID are pinned in protocol.json.
- Development manifests: /nas-data/vlm/yyy/tracevl-data/core-transfer-v1-f1c19a7/{nextqa,ovo}.jsonl. They contain1,744 NExT-QA questions/200videos and674 OVO questions; manifest hashes are pinned in protocol.json. All are reused development data.

The old feature-cache argument was /data/yyy/tracevl-runs/t1-mainline-20261130-001/train-features, with an identity-digest subdirectory. It holds32-frame features and cannot supply128-frame observations. Its full population size does not establish that all 40K examples are cached. It may support a mechanical flow only.

## Fast preparation without a new download project

1. Filter existing TRAIN using saved metadata: duration ≥64 seconds and physical frame count ≥128. Exclude known development source aliases/exact bytes as existing preparation already does. Never use model scores or answers to select eligible media.
2. Retain all 2,418eligible QAs on 833source videos, with the ordinary seed17 global shuffled stream. This explicitly amends the initial4,096unique-question target before training. Freeze selected IDs, source counts, manifest hash and realized update schedule before evaluation. Report duration/source/task counts; no evidence annotations may be invented.
3. Decode only the selected observations, checking128 distinct valid PTS, chronological completed pairs, source-byte identity and no query-cutoff violation. A cached header screen is not full-decode qualification. Failures remain visible; any replacement follows the fixed eligibility/selection rule before training.
4. If4,096eligibleQAs are unavailable, report actual availability and amend the plan explicitly. Do not spend 48 hours building a new corpus or silently substitute a 32-frame result.
5. Preserve the entire declared observation. Keep the current uniform sampler with steps=64 and recent_hz=None. In SharedVisionSamples, merely changing steps does not enable fixed-rate sampling; that is intentional for this protocol.

Recovery002 reuses /data/yyy/tracevl-runs/t2-quick-20261130-001/{flow-features,train-features} via shared_cache_root. These are the qualified T2 128-frame caches, distinct from the earlier T1 32-frame cache. The native/data/backbone/feature-cache producer hashes and observation identity remain unchanged. Reuse frozen features/actual PTS across all arms; never cache trainable projections or change provenance to manufacture a hit. Storage should be estimated from actual grids: observations ×64 blocks ×grid_area ×hidden_width ×dtype_bytes, plus prompts/metadata.

## Fixed training budget

Use all four GPUs: microbatch 1 / rank × accumulation 4 gives global 16. Each arm runs256 updates =4,096 additional QA presentations; this is not a full40K epoch. Existing inherited LoRA exposure is reported separately. Use the same QA order, bank, current prefix, source times, initial tensors, LM LoRA rank 8 / dropout 0, AdamW/zero weight decay, global clipping 1, and cosine schedule. LM LR=2e-5; new-reader LR=2e-4 in every arm. Main loss is answer CE including EOS; no KL/localization auxiliary loss in this quick comparison. Four decode workers and --prefetch-accumulation prepare all four rank-local accumulated questions together before their forwards, retaining the identical QA/microbatch order. This adds no cached trainable projection or LM state and claims no speedup before measurement.

Save every 16 updates for recovery; final 256 is fixed in advance. Checkpoint 128 is for recovery and engineering inspection, not score-based selection. Confirm real LoRA and reader movement after multiple updates; zero-initialized output projections can delay inner gradients. Do not reuse the old optimizer. Existing train.py initial-checkpoint guards assume old model contracts, so a new T2 loader must authenticate and load the common adapter deliberately.

Each arm repeats a real four-rank two-update flow using actual 128-frame observations under the corrected source. Old 001 flow passes do not substitute for the new parser qualification. A 32-frame mechanical check cannot become the architecture result.

## Complete evaluation and reading the outcome

Evaluate all 1,744 NExT-QA and674 OVO rows, preserving source IDs and query times. Uniformly sample at most128 distinct frames from each declared causal prefix. For short prefixes use the largest available even count; no repeated frames, query shifts, or exclusion of early rows. Record exact frame counts and observed spans. The old fixed32 OVO hold/warmup decisions remain historical records, not a reason to drop twelve rows here.

Co-reported primary quick diagnostics are mean gold option-normalized first-answer NLL gains NLL(S)−NLL(P) and NLL(U)−NLL(P) on all NExT-QA. Co-report strict greedy accuracy, option accuracy, malformed outputs, frozen task strata including TN/TP/TC, and OVO backward/realtime task macros. Greedy generation allows8 tokens. Use source-cluster paired95% intervals,4,000 draws, seed 23. Task labels and duration are not proof that old visual evidence is necessary.

A favorable P−U value interaction with no accuracy/perception regression motivates the separately specified longer continuous experiment. A null short training result does not establish general equivalence. Positive reused-development results are also not final paper evidence. No automatic expansion or threshold revision based on partial scores.

## Runtime expectations and completion evidence

The previous warm32-frame Plain run spent719.68 seconds on128 updates; T0 spent760.22 seconds. Those are context only: T2 shortens LM self-attention but expands observation encoding4× and adds a new reader. They do not establish its speed.

After 16 real 128-frame updates, estimate the three-arm total from768 updates plus missing-cache construction, startup and complete evaluation. Report cold-cache and warm-update times separately, with measured peak memory. Recovery runtime root: /data/yyy/tracevl-runs/t2-quick-20261130-002. The root agent owns A100 launch/status; completed 460-video metadata may be copied from001 and reused only when its complete marker, cohort counts and index hash match. The controller creates no duplicate metadata child in that case, waits only on a child it created, and cleans up that child on failure. A launched validation flow is not yet a completed experiment.

Required completion evidence: source revision; qualified TRAIN IDs/SHA/counts; common adapter authentication; identical schedules/initialization; actual 128-frame PTS and bank ownership; multi-update gradients/parameter movement; complete final 256 checkpoints; all evaluation IDs and paired estimates. T1 or other prior scores cannot be reused as T2 predictions.
