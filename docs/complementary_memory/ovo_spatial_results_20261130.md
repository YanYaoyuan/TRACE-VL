# Completed same-frame spatial control

The complete 674-question control finished normally on 30 November 2026 after **24min54s**. All four workers exited zero, all 674 dense-arm generations exactly reproduce the previous independently verified baseline, and all 1,348 new generated answers are present. Independent CPU verification reproduces all 59 numeric checks within 1.43e−14.

**The current 4×4 pooling intervention reduces realtime perception under the fixed original 4B/fresh-state setup.** This is a diagnosed compression cost, not an improvement from new training and not proof that historical memory is intrinsically harmful.

## Matched result

Weights, selected recent frames, timestamps, prompts, fresh-state lifecycle, generation settings and next M-RoPE positions are held fixed. All674 cases use the same four sampled frames in both arms. Dense spatial tokens are replaced by 4×4 bin means in the compressed arm. Token count and KV cost change intrinsically with this compression intervention.

Scores are task macros under the pinned upstream OVO MC scorer. The MC average gives backward/realtime equal weight and excludes FAR; it is not official OVO overall.

| Representation | Backward | Realtime | MC two-category average |
|---|---:|---:|---:|
| Native dense tokens |44.50%|70.04%|57.27%|
|4×4 pooling |40.00%|61.94%|50.97%|
| Pool minus dense |−4.49pp|**−8.10pp**|−6.30pp|
|95% interval |[−9.34,+0.18]|**[−12.17,−4.48]**|[−9.40,−3.33]|

Strict single-letter scoring confirms the realtime direction: 69.41% versus 61.94%, difference −7.48pp [−11.67,−3.69]. The backward interval crosses zero, so its direction does not establish a reliable category-level loss on this sample.

All six realtime tasks decline in the point estimates. Per-task values are descriptive; individual significance is not claimed.

| Task | Questions | Dense | Pooled | Difference (pp) |
|---|---:|---:|---:|---:|
|OCR|74|74.32%|63.51%|−10.81|
|ACR|49|81.63%|69.39%|−12.24|
|ATR|53|75.47%|67.92%|−7.55|
|STU|88|57.95%|47.73%|−10.23|
|FPD|50|70.00%|68.00%|−2.00|
|OJR|69|60.87%|55.07%|−5.80|

## Token tradeoff

Dense reads average 130.29 visual tokens (range120–140), versus 32 for pooling: approximately 75.4% fewer visual tokens. Visual-prefix KV counts average 153.48 versus 55.19, excluding the disposable question/answer tail. These are token/prefix accounting observations, not a 75% reduction in total model memory or a measured isolated deployment speedup. Joint experimental peak allocation was 8.80GiB.

## What this establishes

The comparison removes the previous confounds from frame count, observation time, weights and carried state. It establishes a negative effect of the tested compression intervention on realtime perception in this reused OVO development subset. Information detail and physical token count are coupled within the intervention, so the experiment does not separately identify their contributions.

It does not assign a causal percentage of the previous Reservoir40-versus-dense gap to pooling, and it does not settle all historical-KV or recurrent-state interference. Historical reading and its learnability remain separate questions. The public-task baseline's 44 Reservoir-only backward successes remain an answer-aware overlap observation, not a trained routing gain.

## Integrity and execution

The experiment reuses staged `/data` videos and the frozen original 4B model. It decodes the union of selected frame indices once per source and encodes one two-frame block per vision call. Both representations are derived from the same dense features. Every dense result is compared with the previous raw token/text/EOS dictionary before source results are published; every full-run smoke repeat also matches its earlier decoded RGB hash.

Independent verification loads only a local tokenizer, with no language/vision model forwards or project scorer imports. It checks source/model/code/input hashes, 674 new result hashes and 674 reference-prediction hashes, all frame selections/PTS, matching prompt identities and next positions, token budgets, all 1,348 token decodes, 674 exact dense reproductions, complete macro scores and all paired intervals. It uses cluster multiplicities/matrix products independently of the producer's indexed bootstrap implementation. All59 numeric comparisons agree within 1.43e−14. Intervals use260 exact-video-byte clusters, 10,000 draws and seed 7.

- Run: `/data/yyy/tracevl-runs/ovo-spatial-control-20261130-001`.
- Input: `aab05e0fbbf42b66deddf0f45e80b8762c0ed72a951aa5b1b5a09991a6cc632b`.
- Raw report SHA256: `38301b1777693a7404f730e74567d8e20324a27e2088e273b74fd0a731617b26`.
- Verification SHA256: `48b64db9a16fe7f743566b79abdd6c3ffa1c2b2fc95f471a63a4c1d313cf0aff`.

## Next model change

Protect the native dense recent-frame path and investigate separately enabled historical evidence. An empty/disabled memory path must exactly recover the dense recent baseline; inserting zero-valued memory tokens is insufficient because those tokens still alter state and positions. Train any gate or utility predictor on source-separated training data, with current-scene preservation supervision and a matched trained baseline. Public development answer labels must not become route-training labels.

This is a candidate design direction, not an implemented or validated improvement. The unsuccessful uniformly pooled reader recipe is not expanded from this result.

[All scores and intervals](results/ovo_spatial_development_20261130.json) · [Independent verification](results/ovo_spatial_verification_20261130.json) · [Fixed control protocol](ovo_spatial_control_20261130.md)
