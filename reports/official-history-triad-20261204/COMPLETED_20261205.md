# Completed fixed-weight history triad

Execution update5 December2026: the user's subsequent correction closes the evidence-review-first schedule below. The [active model mainline](../../docs/core_vlm/mainline.md) now prioritizes implementing a QA-trainable core and paired checkpoints; completed diagnostic recommendations are not training launch prerequisites.

The three arms completed on **4 December 2026 at 19:04:40 China time**, with all **3,035 decisions per arm** retained. The same grid256 checkpoint shows a task trade-off: full history improves the backward-task aggregate, while recent-only improves realtime perception. REC counting benefits from history and also shows an exploratory dense-over-compressed gain. Overall differences remain unresolved. Crucially, the dense-versus-compressed backward gain concentrates in **HLD correct abstention**, so it does not demonstrate recovery of old localized visual details.

All arms use identical acquired frames, prompts, raw greedy generation limited to 8 tokens, dense features and scoring formula. Compressed history pools older blocks to 4×4 tokens and retains the last two blocks dense. Recent-only reads those same last two sampled blocks/four frames, preserving timestamp text and recomputing compact native MRoPE.

| Readout | Backward | Realtime | Forward | Overall | Mean prefix tokens | Mean / median / P95 request seconds |
|---|---:|---:|---:|---:|---:|---:|
| Full | 49.88 | 61.98 | 48.37 | 53.41 | 4,734.49 | 1.464 / 1.451 / 1.730 |
| Compressed | 44.97 | 64.51 | 48.49 | 52.66 | 1,766.97 | 0.936 / 0.903 / 1.196 |
| Recent | 41.25 | 70.15 | 42.75 | 51.39 | 258.21 | 0.520 / 0.471 / 0.761 |

Scores are percentages under the unchanged official category/task-macro formula. They are not question-weighted accuracy. The following differences are percentage points with exploratory 95% paired exact-source-byte-cluster intervals: all 644 source records, 642 byte clusters, 4,000 draws, seed 23.

| Left minus right | Overall | Backward | Realtime | Forward |
|---|---:|---:|---:|---:|
| Full − compressed | +0.75 [−0.72, 2.23] | +4.91 [1.76, 8.06] | −2.52 [−5.08, 0.003] | −0.12 [−1.93, 1.71] |
| Full − recent | +2.03 [−0.017, 4.20] | +8.63 [4.46, 13.02] | −8.17 [−11.48, −4.74] | +5.62 [2.86, 8.54] |
| Compressed − recent | +1.27 [−0.59, 3.23] | +3.72 [−0.073, 7.66] | −5.65 [−8.51, −2.79] | +5.74 [3.04, 8.62] |

Full/compressed ratios are **2.68× prefix tokens, 3.72× visual tokens and 1.56× mean request latency**. Full/recent ratios are 18.34×, 31.04× and 2.82× respectively. These are ratios of means. All 3,035 requests per arm hit existing dense features with zero writes. Timers include clip hashing, metadata, feature loading, prefix construction and generation; they exclude model initialization, queueing and the outer descriptor precheck. The sequential warm waves do not measure a new four-frame acquisition pipeline or an isolated repeated hardware benchmark.

A complete pinned-annotation audit confirms that **all 186 HLD gold options normalize to “unable to answer.”** Correct counts are full 60, compressed 37 and recent 47. Full−compressed HLD is +12.37 pp [6.35, 18.72], accounting for most of that backward-aggregate gain. This is a correct-abstention result; the proposed spatial-detail recovery mechanism remains unverified.

Dense history has no established advantage over compression on the other backward tasks: EPM full−compressed is +1.68 pp [−3.15, 6.38], and ASI is +0.68 pp [−4.70, 6.08]. Both history arms improve ASI over recent: full +12.84 pp [4.46, 21.48], compressed +12.16 pp [4.90, 20.00]. These are task-level findings; category membership does not establish an individual question's evidence dependency.

REC supplies a positive accumulated-history counting result: full is 279/698 (39.97%), compressed 247/698 (35.39%) and recent 108/698 (15.47%). Full−compressed is +4.58 pp [0.45, 8.77], full−recent +24.50 pp [18.70, 31.09], and compressed−recent +19.91 pp [14.71, 25.68]. This supports the value of accumulated history for counting; it does not identify a localized spatial-detail mechanism.

The [archived three-branch architecture brief](../history-triad-decision-20261204.md) therefore needs a mixed reading. Overall full/compressed equivalence is unestablished because its interval extends outside the frozen ±2 pp margin. Clear category differences also prevent an “all indistinguishable” conclusion. Before selecting an operator, review question-level REC/EPM/ASI evidence and both directions of answer flips, separate HLD abstention from retrieval, and preserve the realtime gains of recent-only. Supporting evidence locations remain unknown until validated; no next-core training is triggered by this report.

The [final anonymous report](final-report.json) passed an independent arithmetic audit of 166 numeric equalities, including task/category/overall scores, paired point differences, interval flags and timing sums. Full timed generation exactly replays the saved grid-trained/full-read (GF) outputs. The [independent A100 audit](audit-20261205.json) passed on 5 December: all 9,105 triad raw outputs and 3,035 private table rows matched their IDs, gold, geometry, tokens and timing; all 12,140 baseline response hashes were preserved; and the source-bound 4,000-draw, seed-23 paired bootstrap replayed exactly. OVO has informed development; comparisons are exploratory and unadjusted, with broader training/common-origin overlap unresolved. This fixed-weight diagnostic adds no new training, architecture claim or official submission.
