# T2 complete pilot: no evidence for scaling the pair reader

All three four-A100 training arms finished their fixed final-256 checkpoints. All six development evaluations completed: 1,744 NExT-QA and 674 OVO questions per arm, 7,254 raw generations in total. The common-input, checkpoint, initialization, realized-schedule and provenance gates passed before comparing outcomes. The run is `/data/yyy/tracevl-runs/t2-quick-20261130-002`.

| Reader | NExT-QA strict / choice | OVO strict / choice | NExT-QA option NLL | OVO option NLL |
| --- | ---: | ---: | ---: | ---: |
| Joint pair P | 1,249/1,744 (71.617%) | 350/674 (51.929%) | 0.791972 | 1.174799 |
| Independent unary S | 1,242/1,744 (71.216%) | 356/674 (52.819%) | 0.786809 | 1.157318 |
| Marginal product U | 1,243/1,744 (71.273%) | 354/674 (52.522%) | 0.789962 | 1.172802 |

Every output was valid under the strict single-letter protocol, so formatting does not explain these contrasts. The cohorts are reused development data, not final official benchmark scores.

P minus S on NExT-QA is +0.401 pp, source-cluster 95% CI [-0.170, +0.978]. There are 16 P-only correct answers and 9 S-only correct answers. The co-primary NLL direction is unfavorable: NLL(S)-NLL(P) is -0.005163 [-0.009249, -0.001241]. P minus U is +0.344 pp [-0.234, +0.946], with NLL(U)-NLL(P) -0.002010 [-0.005700, +0.001633]. Neither establishes the proposed joint-value benefit.

On OVO, P minus S is -0.890 pp [-2.044, +0.290], with 4 P-only and 10 S-only correct answers. NLL(S)-NLL(P) is -0.017481 [-0.025950, -0.009968]. The realtime task-macro accuracy contrast is -1.242 pp [-2.613, -0.002], an auxiliary reused-development result that adds concern. The backward macro contrast is +0.196 pp [-1.629, +2.156]. Full precision and all U comparisons are in [the complete report](RESULTS_COMPLETE_20261201.md) and [JSON](final_report_20261201.json).

## Decision and one next model experiment

Do not scale this P implementation. Its small uncertain NExT-QA accuracy increase does not override the unfavorable predeclared NLL comparisons. This is a one-seed short-training result for this implementation and recipe; it does not establish that relational video modeling is generally ineffective.

The next package is a matched, jointly QA-trained native-path control: R retains the exact recent-only native input, and F supplies fixed pooled history in the native prefix plus the same dense recent blocks. Both use the same 128 observations, common initializer, qualified TRAIN rows, order and final-256 budget. A zero-update initializer is evaluated on R's exact input. Existing S/U/P results remain available for secondary comparisons after observation checks. This separates training/regime and interface questions without adding another architecture. It is a planned new run, not a result or a claim of isolated causality. The old Plain32 score is not a matched reference.

The conditional continuous-ingestion P follow-up is held after this result.

## Evidence and scope

Each arm saw 2,418 distinct TRAIN QAs on 833 videos and 4,096 additional presentations, including 1,678 repeats. All inherited the same authenticated Plain checkpoint after 128 updates under its earlier 32-frame layout; the checkpoint name does not mean 128 training frames. The new pilot used 128 actual uniformly sampled frames over the complete declared prefix, 62 historical blocks plus two recent blocks. It tested offline sampled-prefix QA with fresh LM state. Reservoir eviction and carried Gated DeltaNet memory were not exercised. All arms had 14,211,072 trainable parameters and a 10.185 GiB measured peak allocated training footprint per rank.

The independent CPU verifier imports no project scorer or model. It reconstructs 331 report numeric values, 7,528 exact counts, 9 booleans and 7,254 raw FP32 NLL values from the compact raw outputs. It passed with no failures; maximum FP64 report discrepancy was 4.44e-16. Raw saved FP32 NLL has a separately declared 1e-6 tolerance. See [audit](independent_numeric_audit_20261201.json), [verifier](verify_complete.py) and [complete evidence bundle](complete-evidence_20261201.json.gz), SHA256 `ec203fbfb95b9a107bb9a5c8f73eceeae07702299c0934b5ebaad92aaaeedbb2`.

## Engineering recovery and cache preparation

Attempt 001's timestamp-wrapper failure was corrected before all arms restarted in 002. The frozen 002 source/protocol was not changed during training or evaluation. CPU contracts, actual four-rank flows and checkpoint side-tensor restoration passed on A100.

OVO's uniform decoder continued scanning after the last selected frame. A separately identified cache producer uses early stopping and eight codec threads, retaining one filter/output thread. Eight actual observations passed exact RGB and complete native-audit/input-ID equality against the canonical evaluator before publication. Newly prepared cache entries record this external producer and gate hashes; existing entries are never overwritten. The bounded concurrent workers added 490 observations in 489.54 s, then released their GPUs before the next model arm. Their source, receipts and validation programs are included in the evidence bundle; see [native parity](external_cache_native_parity_20261201.json), [preparation receipt](external_cache_preparation_20261201.json) and [producer](fast_eval_cache_worker.py).

Cold preparation and warm reuse differ across arms. Update wall totals and cache timings are not isolated module-throughput measurements. The main evaluator, frame selection, causal cutoffs, model weights and scoring protocol remained fixed.
