# T1 core-model pilot: completed matched comparison

The final128 checkpoints and all five1,744-question NExT-QA evaluation arms are complete and independently audited. T1 is77.58%, Plain77.47%, T077.98%; both primary intervals cross zero and the frozen progression rule fails. See [final_results.md](final_results.md), [the result](evaluation_report.json) and [independent audit](final_evaluation_audit.json). The next prepared action is fixed-weight all674 OVO warm-up evaluation; no larger CCM training has been launched.

The implemented candidate is CausalCorrespondenceMemoryPool (CCM). Video-QA answer loss trains its visual compressor and LM LoRA together. This experiment compares CCM against fixed pooling (Plain) and the ordinary causal temporal adapter (T0), with the same 32 sampled frames, 14 compressed historical blocks, two dense recent blocks, initialization and sample order. This is bounded causal-prefix training with fresh LM state per QA; it does not establish continuous full-source LM memory.

## Observed execution

The source revision is `4c7d33195c067b430e34a6ca6f3547260a744d51`. The A100 run is `/data/yyy/tracevl-runs/t1-mainline-20261130-001`. The immutable source snapshot is its `source/` directory. Lint and 85 related contract tests passed on A100. All three four-rank, two-update engineering flows saved and verified their checkpoints, with identical initial LoRA hashes and realized QA order.

[runtime-001.json](runtime-001.json) records the first six actual T1 pilot updates, independent LoRA/module gradients, optimizer movement, source/model identities, and flow checkpoint receipts. Transport query/key, predictor, recurrent and decay parameters all receive nonzero QA gradients after initialization. T1 flow peak allocation was 10.16 GiB per rank. Recent pilot updates took approximately 15–21 seconds each, including decoding and feature-cache creation; these observations are not a deployment-throughput result.

The initial receipt above is retained as an historical snapshot. Final checkpoint and QA evidence supersedes its pending status; engineering checks alone do not establish accuracy improvement or novelty.

## Frozen data and recipe

All 39,997 existing TRAIN QAs across 20,371 videos passed the frame-count/duration eligibility screen. The published training manifest is byte-identical to the existing corpus, SHA256 `0494dd154d813ebaea11124a3a605e585d05715dcfecb5c7ec527f1e670c3a21`. This screen is not a new full-decode certificate: native decoding checks the actual sampled PTS and frame distinctness as examples load.

[config.json](config.json) freezes four ranks, microbatch 1, accumulation 4, fresh rank-8 LoRA, zero dropout, AdamW LR 2e-5, seed 17, answer CE only, 128 updates, and checkpoint saves every 32 updates. Each arm presents 2,048 QAs from the full eligible population; it does not train a complete 40K epoch. The final checkpoint is selected in advance, with no evaluation-based checkpoint choice.

[controller.py](controller.py) runs A100 lint/contracts, engineering flows, T1, Plain and T0. [qualify.py](qualify.py) creates the technical eligibility receipt. Execution uses the existing `/data/yyy/TRACE-VL/.venv` and local original 4B weights; no environment changes or weight downloads are required. The source was deployed with `git archive` of the pinned revision, including `src`, `tests`, `configs` and `pyproject.toml`.

## Fixed development evaluation

The independent evaluation queue has started CPU qualification (460 media files) in parallel with training. Its GPU jobs wait for all three verified final checkpoints; see [evaluation-launch.json](evaluation-launch.json). [evaluate_queue.py](evaluate_queue.py) pins the protocol and records complete-cohort holds.

[eval_protocol.json](eval_protocol.json) fixes reused NExT-QA 1,744-question and OVO 674-question development cohorts. Train-source aliases, exact media hashes and 32 causal-frame availability must pass before scoring each complete cohort. A failing cohort is held in full; the independent eligible cohort may continue. Evaluation uses final checkpoint 128, raw greedy generation, co-reported option logits, matched Plain/T0/T1/Original-mixed, and an explicitly larger-budget Original-full32 reference.

The primary exploratory comparison is NExT-QA strict accuracy, T1 minus Plain and T1 minus T0, with source-cluster paired intervals. OVO reports available backward/realtime task macros separately. These internal native-prompt, sampled-prefix development evaluations are not full official OVO or StreamingBench scores. Full official evaluation and external Mage/MOSS comparisons remain required.

[prior-art.md](prior-art.md) records the closest overlaps and candidate-specific claim limits.
