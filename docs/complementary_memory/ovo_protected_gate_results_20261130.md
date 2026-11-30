# Completed frozen-gate OVO development transfer

All 674 questions / 260 videos completed normally on four A100s in **53min38s**. Both Original4B branches reproduce every prior raw generation exactly; the 260 decoded RGB lineages also match. The learned gate **selects history on all 674 questions**, so its output is exactly the fixed history branch on this development set. The native free-text holdout CE benefit does not transfer to this OVO MC interface.

## Complete task-macro scores

| Policy | Backward upstream | Realtime upstream | Backward strict | Realtime strict |
|---|---:|---:|---:|---:|
| Dense recent2 |44.50%|70.04%|44.50%|69.41%|
| Fixed history |43.46%|58.77%|42.34%|53.77%|
| Learned gate |43.46%|58.77%|42.34%|53.77%|
| Predeclared entropy rule |49.60%|70.63%|48.48%|67.89%|

These are the previously reused nine-MC-task development results, excluding FAR and official overall. Strict scoring accepts only the single gold letter after whitespace trimming; the pinned upstream scorer uses substring matching.

The two predeclared primary gate-minus-recent category comparisons are:

- Backward: −1.04pp, 97.5% interval [−7.75,+5.83]; no established gain.
- Realtime: **−11.27pp [−16.99,−5.92]**; the loss is clear.

Strict realtime also declines: −15.64pp [−21.47,−10.13]. The gate is closed as an unsuccessful transfer candidate; its native CE result must not be presented as public accuracy improvement. Increasing its training scale without correcting the interface/target mismatch is not scheduled.

## Entropy control

The entropy rule was fixed before this evaluation, with no learned threshold or public-label fitting. It chooses history on 288/674 questions.

Under upstream scoring, entropy-minus-recent is backward **+5.11pp**, 95% interval **[+0.87,+9.53]**, and realtime +0.59pp [−2.32,+3.50]. The equal-category MC average changes +2.85pp [+0.27,+5.50]; this is not official overall.

Strict scoring is less conclusive: backward +3.98pp [−0.44,+8.71], realtime −1.53pp [−4.93,+1.84], and MC average +1.23pp [−1.53,+4.11]. There are 27 malformed entropy-selected responses, versus 2 for recent and 48 for fixed history/learned gate. The control is a useful baseline and a positive upstream-scoring clue; it is not a validated learned method or proof of current-perception noninferiority.

## Routing diagnosis and integrity

The independent verifier checks all 260 new/260 old source receipts, 674 old question receipts, 1,348 unique token decodes, the frozen model/helper/gate identities, causal query bounds, both exact branch generations and all decisions. It independently recomputes gate utilities with `math.fsum`, task macros and cluster bootstrap intervals. All **119,429 numeric entries** agree within **1.43e−14**, with no model forwards. Smoke/full feature values also agree exactly on their shared questions. This checks stored artifacts rather than regenerating pixels or proving QA grounding.

A separate gold-free stored-feature diagnostic finds all OVO utilities above the fixed0.05 threshold: minimum0.05585, median0.21713. Native validation utilities had median0.09456 and included negative values. The fitted intercept itself is0.06376. OVO has8.75% of standardized feature entries outside three TRAIN standard deviations, versus0.31% in native TRAIN. The mean contribution from the recent prompt projection shifts by+0.12351. These measured shifts explain the algebra of the positive predictions; they do not isolate the causal contribution of prompt format, task mix, endpoint versus online query timing, or the declared memory-seed transfer.

The result is not a corrupted recent baseline: upstream realtime has30 history-only successes but74 history-only losses versus recent, all selected by the gate. On backward questions it has38 gains and41 losses. These are descriptive branch-correctness counts, not causal evidence of historical necessity.

- Run: `/data/yyy/tracevl-runs/ovo-protected-gate-20261130-001`.
- Input: `adcb54ee9451a3cabd08ad7b1fc23e1f5c8e2823feaa257c88963b2a670aa3fb`.
- Raw report SHA256: `d15d9ea6dbba442b48fed810ab26a83f871237055b27842e03d82aafc5eecb8a`.
- Frozen gate SHA256: `5f787c4593b95e2162d02268651476ddf24ec458611766a6569b668d183f4bbd`.

## Next bounded work

One fixed CPU ablation completed using existing stored features: raw history-minus-recent differences, TRAIN RMS scaling, exchange-symmetric ridge with zero intercept, unchanged λ1 and threshold0.05. Its weights were sealed before the replay script opened OVO features and labels. This is explicitly adaptive development prompted by the failed transfer; it is not an independent confirmatory benchmark. There was one variant and no parameter sweep on OVO answers. It selected history on63/674 questions and scored43.90% backward /68.90% realtime upstream (strict43.90% /67.84%), still below the dense baseline. Native heldout CE remained improved at2.41414, again failing to transfer. All16 A100 CPU fixtures and lint passed; total CPU controller time was1.46s with no model forwards. This ablation removes the all-history collapse but does not establish an accuracy gain. [Replay results](results/relative_utility_development_20261130.json) and its explicit adaptive scope are retained.

Real MC TRAIN data already exists on `/data`: the checked39,997-row manifest contains29,928 four-option QAs across16,706 source groups. Duration/PTS and source exclusions still need qualification for a streaming calibration cohort; missing top-level query-time fields are not evidence that no eligible long clips exist. A format-aligned calibration run must use TRAIN questions, source-separated validation and the same MC prompt/letter objective, without fitting OVO labels.

[Complete scores](results/ovo_protected_gate_development_20261130.json) · [Independent verification](results/ovo_protected_gate_verification_20261130.json) · [Gold-free feature diagnostic](results/ovo_protected_gate_feature_drift_20261130.json) · [Fixed evaluation contract](ovo_protected_gate_20261130.md)
