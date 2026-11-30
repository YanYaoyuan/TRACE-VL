# Fixed OVO development transfer of the TRAIN-only utility gate

The 128-training/32-validation native QA pilot is complete and independently verified. Its gate improves heldout answer CE over dense recent2, but its additional benefit over the stronger fixed history arm remains uncertain. This run freezes that exact gate before its first OVO transfer evaluation; no OVO answers fit or adjust it.

## Fixed candidate and controls

- Original4B weights, processor, pixel budget, two-Hz observations, native M-RoPE handling and raw full-vocabulary greedy generation stay as in the completed OVO baseline.
- Recent: independent fresh replay of the latest two dense temporal blocks.
- History: independent carried pooled Reservoir8+32 prefix with the original OVO source-hashed seed17 rule.
- Gate: the saved training-only 70-feature ridge predictor, with saved TRAIN normalization, fixed projection32/seed17 and threshold0.05. Return one whole branch generation unchanged.
- Entropy: choose the branch with lower tail-only full-vocabulary next-token entropy, using the same two predictions.

The fitted gate is `858d10938ea22bb4ba2118e2a1218fe385ec69869480a5bf7a98d5856aa9e0d8`; gate-file SHA256 is `5f787c4593b95e2162d02268651476ddf24ec458611766a6569b668d183f4bbd`. The native fit used constant memory seed17. OVO retains its existing source-hashed seed to keep the sealed baseline fixed. This memory-seed and free-text-to-MC prompt transfer is explicit; it is not tuned after public scoring.

The same 674 reused development questions / 260 videos / nine MC tasks are evaluated. This excludes FAR and official overall. No untouched final questions are opened. Known source aliases and exact media bytes of all gate TRAIN/validation videos were checked against OVO; unknown reencodings and pretraining overlap remain uncertified.

## Technical gates

Before GPU use, run the new inference tests and existing protected-feature/native-generation tests on A100, plus targeted lint. Preserve the exact training feature-extractor bytes. Copy original execution helpers byte-for-byte; the two added gate modules must not silently modify prior helpers or the completed reference runs.

Four fixed old smoke sources must pass the unchanged OVO native-packing / cached-versus-uncached0.5 maximum-logit check and raw cached/uncached full-generation check. This is the original OVO contract, distinct from the explicitly amended native TRAIN pilot contract.

Every question in smoke **and full evaluation** must regenerate both baseline raw dictionaries exactly: token IDs, decoded response, EOS/truncation and stop metadata. Every source's complete decoded RGB lineage must match its old Original4B reference. Feature extraction and generation run only on disposable forks; live state, KV values, positions and retention RNG remain unchanged. Publish one complete source atomically; never report incomplete-source quality.

## Readout

Co-report the two primary gate-minus-dense-recent task macros, backward and realtime, with97.5% pointwise bootstrap intervals for the two category comparisons and95% intervals. Strict single-letter scoring is secondary to the pinned upstream substring scorer. Co-report always-history and entropy controls, gate use by task and the descriptive equal-category MC average. The MC average is not official overall. Gate-minus-history and entropy-minus-recent are secondary95% comparisons.

Use10,000 exact-video-byte cluster bootstrap draws, seed7. There is no accuracy threshold for continuing the full run and no partial-quality peeking or public-label refitting. Store upstream-format raw responses as private artifacts; keep malformed generations in denominators.

The experiment regenerates both branches for exact controls and shared feature extraction. It does not measure a production deployment speedup or equal compute with the recent-only model. Four A100s run one source shard each, with an owned three-hour full-phase watchdog and a four-hour outer ceiling. A measured smoke-based planning estimate is recorded before full startup; watchdog ceilings are not ETAs.

Run root: `/data/yyy/tracevl-runs/ovo-protected-gate-20261130-001`. [Verified training-only result](protected_recent_results_20261130.md).

The launch passed 59 targeted A100 CPU tests and lint. All four real-model smoke sources passed the unchanged OVO contract, reproducing both branches on all seven smoke questions and the old RGB lineage. Full evaluation then started on four A100s; the measured planning estimate is 4,002 seconds (about67 minutes), not a completion guarantee. Launch/input/code receipts are in `results/ovo_protected_gate_launch_20261130.json`.

This fixed run is now completed and independently verified. The learned gate collapsed to history on all674 questions; the native CE improvement did not transfer. [Complete results](ovo_protected_gate_results_20261130.md).
