# Complete result - 1 December 2026

The [completed comparison and decision](COMPLETED_20261201.md) finds NExT-QA F82.053% versus R71.789%, +10.264pp [8.129,12.633], with favorable NLL. OVO transfer remains weaker than the common initializer. Both original and anonymous independent audits pass. The frozen protocol below is retained as authored; status fields in it describe preparation, not the final runtime.

# Native-path controls, 1 December 2026

This package asks two baseline questions after the completed T2 comparison: does additional native recent-path QA training help, and does the original native history path help beyond that recent path? It adds no reader, memory writer, event gate, or architecture search.

## Fixed arms and estimands

- **Initial recent:** read-only common Plain128 LoRA, evaluated with exactly the new 128-sampled observation and the same two dense recent blocks as R. Its parent training used 32 sampled frames; that old evaluation score is not a matched reference here.
- **R / recent:** the same initialization, then 256 updates using only two native dense recent blocks.
- **F / full:** the same initialization and QA order, then 256 updates using the native grid path with 62 historical 4×4 blocks plus two dense recent blocks. No additional adapter parameters are allocated.

The two fixed NExT-QA contrasts are NLL(initial recent)−NLL(R), and NLL(R)−NLL(F), with strict/choice/format results alongside them. Positive NLL gain favors the newly trained R and F respectively. Neither contrast needs to be positive for the package to produce its report. R−initial measures additional training under the recent interface. F−R changes historical evidence, token budget and computation; it is not an isolated proof of temporal causality or equal-context architectural capacity.

## Reused data, weights and cache

Use the exact T2-qualified 2,418 TRAIN QAs on 833 sources and its fixed 256-update schedule. Each arm presents 4,096 QAs, including 1,678 repeated presentations. The selected-manifest and schedule hashes are pinned in protocol.json. All examples retain their complete declared prefix; 128 physically distinct chronological frames are sampled uniformly. These are offline sampled-prefix controls, not continuous 2fps ingestion or persistent LM state.

Both arms load the authenticated T1 Plain checkpoint update128 with fresh optimizers and the explicit --allow-native-observation-migration flag. Only the declared 16→64-block observation migration is allowed. LM LoRA is rank 8, LR 2e-5, dropout 0; there is no KL, temporal module or side-attention module. Four GPUs, microbatch 1 / rank and accumulation 4 preserve global 16. Prefetch uses four decode workers; save every 16 updates; final 256 is fixed.

New run root: /data/yyy/tracevl-runs/native-path-20261201-001. Keep the new source snapshot and all new output isolated. Copy the exact train/schedule/qualification/flow and completed evaluation metadata from T2 attempt002, verifying their hashes. Reuse attempt001 flow/train feature-cache roots. The four frozen visual producer hashes must remain identical; changing training or recent-prefix packing code must not masquerade as a new visual observation producer.

Evaluation uses native_path_evaluate with --shared-eval-root pointing to attempt002 and its existing eval-features/index. This preserves the already warm 128-frame cache namespace, including verified external entries. No new video-download or decoding project is part of this package.

## Queue and completion rule

The controller verifies its release, runs A100 CPU contracts and lint, authenticates inherited assets/common checkpoint, and runs real four-GPU two-update flows for R and F. The flows must show the same initial LoRA and QA order, finite LoRA gradients/updates, and zero added-module parameters. Before either full training arm, run four-shard initial_recent evaluator smokes on both NExT-QA and OVO with --question-limit-per-shard 1. Each smoke uses the complete frozen cohort identity but writes exactly four engineering question units in its own smoke namespace. Its receipt contains counts and hashes only; no report-only call, accuracy or NLL summary is permitted. This catches evaluator namespace, cache and read-only LoRA loading failures before waiting for training. Then train both full 256 arms and evaluate initial_recent, recent and full on all 1,744 NExT-QA and 674 OVO rows using four GPU shards.

Do not inspect quality until both final 256 checkpoints and all six complete evaluations pass. Short causal prefixes use the same maximum-even128 cap as T2; no repeated frames, dropped early questions or shifted query times. Co-report task strata and separate OVO backward/realtime task macros, never an official overall score. Bootstrap source clusters with 4,000 draws and seed 23; NExT-QA is per-question weighted.

Only after all new results pass their common-input gates may the report optionally compare existing T2 unary S against R. Require identical raw observations, native current-frame inputs and frozen visual producer hashes first. S has extra trained reader parameters; do not describe this contextual comparison as an isolated capacity-matched effect.

The controller writes final_report.json and RESULTS.md through summarize.py. It does not scale training, tune architecture, select a checkpoint from scores, or contact another developer. Root owns A100 deployment and execution. No tests or models were run on the authoring PC while preparing this package.
