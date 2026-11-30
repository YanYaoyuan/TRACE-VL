# Same-frame OVO spatial control

The completed generative development table shows a realtime gap between dense recent frames and the pooled historical configuration. This follow-up isolates the spatial-representation change on the same recent observations, without rerunning the three-model matrix.

## Fixed comparison

Use original Qwen3.5-4B only, the exact674 development questions, existing `/data` videos, official prompts and raw-greedy generation settings from the completed run. Both arms replay fresh state over exactly the same last two completed sampled blocks, up to four causal frames. Valid one-block queries retain their two frames in both arms rather than being dropped.

- `dense2`: preserve all native spatial tokens.
- `pool2`: average into4×4 spatial bins per temporal block, retaining bin-centre coordinates on the original native grid.

Weights, decoded pixels, question text, timestamps, state lifecycle and the absolute next M-RoPE position are identical. Visual-token count and KV cost differ as part of the compression intervention and are recorded explicitly. This is a post-hoc diagnostic of compression on reused public development data, not a new trained method, a matched-token comparison or official OVO overall.

## Reproduction and execution

Every dense-arm generated result must match the prior independently verified `original/native_recent2` result exactly, including token IDs, text and EOS metadata. A mismatch stops the source before publishing its results. Full-run predictions also repeat the fixed four-question smoke exactly. Both arms must retain the same next text position. Raw RGB hashes, selected frame indices/PTS, prompt hashes, actual visual-token counts and cache audits are saved per question.

Questions from one video remain on one shard. The union of selected frame indices is decoded once per source with the existing exact-index FFmpeg path; each vision call still encodes one two-frame block. At most40 decoded frames are kept for a source, and its frame/features are released before the next source. No new data download or full streaming-prefix encoding is needed.

All20 A100 CPU selection/causality tests passed, and four GPU smoke cases reproduced the prior dense results exactly. The controller has started the full674-question comparison on four A100s, yielding1,348 generated answers. Smoke measured71.18 aggregate decode seconds and9.06 aggregate question-compute seconds; its full-run planning estimate is26.3minutes. This is an estimate, not the two-hour phase ceiling. Full workers perform no training. No partial-quality gate is used.

Runtime sources receive safe lint/import cleanup before input freeze. The completed baseline package and all prior outputs remain unchanged. Full reports require exact question coverage, dense reproduction on every question, upstream and strict scores, task/category macros, and10,000 seed7 bootstrap draws over source-byte clusters. Source decode time is counted once per source rather than once per question.

## Provenance

- New run: `/data/yyy/tracevl-runs/ovo-spatial-control-20261130-001`.
- New input: `aab05e0fbbf42b66deddf0f45e80b8762c0ed72a951aa5b1b5a09991a6cc632b`.
- Reference input: `ff96b870b056bd449e8a6aec724cf7ebd6849932ed892db4a2cc49be3d70089b`.
- Reference report SHA256: `5853d39902de612408b1d48d2df09ed4cc2b62bb4881dc6c55cc714a7515030d`.

The code, frozen inputs and CPU proof are archived under `operational/ovo_spatial_control/` and `results/ovo_spatial_control_launch_20261130.json`. The primary control difference is pool2 minus dense2, reported separately for backward and realtime task macros; the MC-only category average is descriptive. Realtime visual detail and historical interference must not be collapsed into an unsupported claim that all memory is harmful.
