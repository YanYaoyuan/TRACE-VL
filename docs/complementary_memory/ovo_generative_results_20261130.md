# Completed OVO generative development baselines

The four-GPU evaluation completed normally at **12:35:25 on30November2026, Asia/Shanghai**, after **3h14m08s** of full inference. All260 sources and674 questions were evaluated under each of three weight configurations and four read policies: **8,088 generated answers**. All workers exited0 and all four GPUs were released.

The tested64-source Reservoir continuation does not improve the same-policy public-task development scores over Plain LoRA. A dense recent-frame configuration performs better on realtime questions. Per-question overlap still reveals complementary successes, motivating a bounded selective-history investigation rather than expanding the unsuccessful reader recipe.

## Complete table

The first two score columns use the **pinned upstream substring scorer**, with equal task weighting within the backward/realtime categories. The MC average gives these two categories equal weight; it excludes FAR and is **not official OVO overall**. The strict columns require a single valid answer letter, allowing whitespace only. All numbers are percentages.

| Weights | Read policy | Backward | Realtime | MC average | Strict backward | Strict realtime |
|---|---|---:|---:|---:|---:|---:|
| Original4B | Reservoir40 | 43.46 | 58.77 | 51.12 | 42.34 | 53.77 |
| Original4B | Recent8 pooled | 45.14 | 62.52 | 53.83 | 45.14 | 61.89 |
| Original4B | Recent2 dense | 44.50 | 70.04 | 57.27 | 44.50 | 69.41 |
| Original4B | Text-only | 43.66 | 37.59 | 40.62 | 43.66 | 37.59 |
| Plain LoRA | Reservoir40 | 42.78 | 58.91 | 50.85 | 42.78 | 58.09 |
| Plain LoRA | Recent8 pooled | 42.89 | 64.34 | 53.61 | 42.89 | 64.34 |
| Plain LoRA | Recent2 dense | 41.71 | 68.78 | 55.24 | 41.71 | 68.78 |
| Plain LoRA | Text-only | 47.63 | 36.11 | 41.87 | 47.63 | 36.11 |
| Reservoir64 | Reservoir40 | 42.76 | 58.62 | 50.69 | 42.76 | 57.80 |
| Reservoir64 | Recent8 pooled | 42.41 | 64.80 | 53.61 | 42.41 | 64.80 |
| Reservoir64 | Recent2 dense | 41.69 | 68.67 | 55.18 | 41.69 | 68.35 |
| Reservoir64 | Text-only | 45.40 | 36.05 | 40.72 | 45.40 | 36.05 |

Recent2 dense means the last **four sampled frames**, represented as two unpooled temporal blocks in a fresh state. Recent8 pooled means16 sampled frames, spatially pooled to16 tokens/block and replayed in a fresh state. Reservoir40 carries recurrent state and keeps8 pooled recent blocks plus32 older pooled blocks. These policies have different frame/token/state budgets. Original4B also uses this declared interface, so its scores are not a reproduction of a published unrestricted native-model protocol.

The population has291 backward questions (EPM142/ASI80/HLD69) and383 realtime questions (OCR74/ACR49/ATR53/STU88/FPD50/OJR69). It is the pre-existing filtered development subset of260 videos, not the full official benchmark or an untouched final test.

## Matched continuation result

At the same Reservoir40 policy, Reservoir64 minus Plain gives:

| Metric | Difference (pp) |95% cluster interval (pp)|
|---|---:|---:|
| Backward task macro | −0.014 | [−1.456,+1.223] |
| Realtime task macro | −0.294 | [−1.578,+1.014] |
| MC two-category average | −0.154 | [−1.079,+0.760] |

There is no established continuation gain. This is not a proof of population equivalence and does not test a learned utility writer, which remains unimplemented.

Plain minus Original4B at Reservoir40 changes upstream realtime by only **+0.14pp**, while strict realtime changes by **+4.33pp**. Original Reservoir40 has48/674 non-single-letter responses, versus4/674 for each adapted reader. Consequently the strict advantage must be considered alongside output-format changes; it is not direct evidence of improved visual memory. Raw generated text and token IDs are retained on A100.

## Read-policy effects and their limits

For Reservoir64, Reservoir40 minus dense recent2 gives backward **+1.073pp [−5.585,+7.617]**, realtime **−10.047pp [−15.241,−5.070]**, and MC average **−4.487pp [−8.791,−0.332]**. Dense recent observations are a stronger tested configuration for realtime questions. The comparison also changes spatial detail, frame count, context and recurrent-state lifecycle, so it cannot prove that memory intrinsically harms perception.

The saved-prediction analysis additionally compares Reservoir40 with pooled recent8, retaining the same per-block spatial representation. Reservoir64 gives backward **+0.358pp [−4.921,+5.885]** and realtime **−6.186pp [−10.043,−2.055]**. Thus spatial detail is not the only possible issue. Historical KV, carried recurrent state and total context still vary together. These additional comparisons are post-hoc and exploratory.

## Complementary answers: a diagnostic upper bound

For Reservoir64 versus dense recent2:

| Question category | Both right | Reservoir only right | Dense recent only right | Both wrong |
|---|---:|---:|---:|---:|
| Backward (291) |88|44|39|120|
| Realtime (383) |188|30|70|95|

This uses upstream scoring. Backward counts are identical under strict scoring; strict realtime has186 both right,29 Reservoir-only,71 recent-only and97 both wrong.

Selecting the correct branch **with knowledge of the answer** would improve the dense recent baseline by **14.53 backward macro points [10.48,18.83]**, **7.74 realtime points [4.87,10.84]**, or **11.14 MC-average points [8.60,13.75]**. Strict-scoring headroom is similar. This is a post-hoc oracle upper bound, not an achieved model gain, deployed retrieval policy, memory-necessity annotation or novelty claim. It does not show that an answer-blind selector can identify those wins on unseen sources.

## Integrity, cost and scope

Independent CPU verification imports no project scorer and loads no language/vision model. It verifies source, model, checkpoint and receipt hashes; decodes all saved token sequences with the local tokenizer; checks exact coverage, timestamps, stream/read budgets, source RGB lineages, prompt identities, EOS handling and upstream-format exports; and independently recomputes the full table and all published paired intervals using cluster multiplicities and matrix products. All **333 numeric checks** match within **1.43e−14**. It checks780 source receipts,2,022 question records,8,088 responses and2,802 receipt hashes. Additional formatting/overlap/oracle analyses use only these saved generations.

All reported intervals use260 exact-video-byte clusters,10,000 bootstrap draws and seed7. Exact bytes and known aliases do not certify all common-origin or pretraining independence. Results cover one retention/training seed on reused development data, nine MC tasks, video-only input and a declared custom generation/streaming interface.

Peak allocated evaluation memory was8.91GiB for Original4B and8.94GiB for each adapted reader. Costs include the jointly evaluated read controls, query forks, integrity checks and parity work; they are not isolated deployment latency or memory benchmarks.

- Run: `/data/yyy/tracevl-runs/ovo-native-baselines-20261130-001`.
- Input ID: `ff96b870b056bd449e8a6aec724cf7ebd6849932ed892db4a2cc49be3d70089b`.
- Data ID: `8161c4e62d5dfddd4b661198b971e0db06396e526b00a5e462db4c5ec5e47105`.
- Raw report SHA256: `5853d39902de612408b1d48d2df09ed4cc2b62bb4881dc6c55cc714a7515030d`.

## Next decision

Retain dense recent observations as a strong baseline and close the current continuation recipe without further scale-up. The smallest missing visual control is fresh pooled2 versus fresh dense2 on exactly the same four frames; this isolates spatial representation more cleanly than recent8 versus dense2. Test it with fixed sources before another full three-model matrix.

The saved-prediction oracle justifies checking whether branch value can be predicted on source-separated training/validation data. Public development answer labels must not train that selector. Any utility writer still needs causal write-time features, a learnability probe and matched trained baselines. A learned route or writer must demonstrate real held-out improvement before its oracle headroom appears as a paper contribution.

[Complete table and predeclared comparisons](results/ovo_generative_development_20261130.json) · [Independent verification and labelled post-hoc analyses](results/ovo_generative_verification_20261130.json) · [Fixed execution protocol](ovo_generative_baselines_20261130.md)
