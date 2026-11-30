# Prepared OVO674 maximum-prefix follow-up

The current fixed-32-frame experiment remains unchanged. Its OVO674 cohort is held in full because 12 original queries expose only 19–27 distinct causal frames. The complete NExT-QA cohort proceeds independently. This preparation defines a separate evaluation protocol and output namespace; it does not change the current report, queries or training.

`core_vlm.evaluate --steps 16 --allow-short-prefix` caps observations at 32 actual frames. For each query with `n` usable causal frames, select `2 * min(16, floor(n/2))` distinct chronological frames by the existing uniform-index rule. This preserves the original observation start/end and query time. No frames are repeated. Odd counts retain the latest available causal frame through uniform sampling.

For the known OVO674 cohort, 662 queries keep exactly the old 32-frame observations, while 12 use 18–26 actual frames. Every model must use the same indices, PTS, pixels and native prompt. The latest two blocks remain dense and preceding blocks retain the 4×4 historical layout. Current CCM guards remain: fewer than three historical blocks are rejected. The known cohort has at least 16 actual frames and satisfies this condition.

Use the same fixed-final128 T1/Plain/T0 checkpoints, Original-mixed, and the separately labelled Original-full reference. Freeze greedy8 decoding and both strict/auxiliary option-logit scoring before inference. Report all674 IDs, frame-count inventory, BT/RT task macros and the 12-query warm-up stratum. Do not use partial accuracy for selection. This remains a custom sampled-prefix development protocol, not full official OVO/FAR/StreamingBench or proof of continuous LM memory.

The flag defaults to false; fixed-budget decoding behavior is preserved. Opt-in records requested, available and selected frame counts, an explicit sampling policy, and the separate run protocol `core-native-qa-eval-max-even-prefix-v1`. Use a new source snapshot and output root. Do not point the running fixed-source evaluation queue at this code.

The meaningful regression tests cover strict defaults, even/odd short prefixes, identical observations for sufficiently long prefixes, variable PTS, nonzero observation bounds, malformed PTS rejection, CLI opt-in and separate run identities. Execute them on A100 or CI; the authoring PC is restricted to source/AST review.
