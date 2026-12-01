# Official native runner integration progress — 1 December 2026

The completed matched calibration study failed its predeclared primary comparisons. Additional training or seeds of that calibration recipe are stopped. The continued native-F checkpoint remains the reference model; the proposed successor must improve the trained model itself.

## Actual A100 work

- Admission v1: twenty CPU contracts passed. The TRAIN-only clip qualified and model features were computed; the first wrapper call failed before a complete receipt.
- Diagnostic v2: twenty-two CPU contracts passed. The sanitized stack identified an unnecessary calibration-question-boundary proof in the plain `none` runtime. The official prompt's whitespace did not satisfy that calibrator's standalone-token subsequence assumption. This issue concerns the new official-template adapter and does not invalidate the completed development results.
- Versioned thinrunner-v2: skips calibration-context construction for the plain baseline only; calibrated modes retain their fail-closed check. Frozen model source, weights, prompt, sampling, token layout and generation implementation are unchanged.
- Admission v3: twenty-six CPU contracts passed on A100. The baseline-only GPU admission started at 19:18 China time and **passed in 93.665 seconds**. All four cases passed exact prefix/features/positions and full-vocabulary first-logit parity, raw token/text/EOS parity, cold/warm feature caching and request isolation; fifteen fresh native caches were constructed. The loaded LoRA digest was exactly `0472d53a3e710e5c8e50f4d8ed64f730d33b28e2e8f6a52316006b9df14e9b95`. The anonymous receipt SHA256 is `3a12d99f2ba9e44139a3679944b954ce795964fd3fd814dff89c1ead93391fb5`, verified against the downloaded bytes.
- A separate CPU census of all 644 OVO source files / 3,035 decisions started with two workers. Its seventeen contracts, including synthetic real-media qualification/resume, passed on A100. At 19:24 China time, nineteen source units had qualified, two units were pending and no holds had been recorded. No official clips or model-quality scores are produced by this census.

Two read operations were blocked by the terminal's empty-prompt guard and were not sent. After the user restored the app, the old process binding was invalid. Root discovered and bound the new matching A100 terminal, confirmed the empty bash prompt, restored tracked execution and fetched the completed receipt. No raw-write fallback, duplicate launch or background-job restart was performed.

## Scope and next decision

V3 admits one TRAIN fixture, four fixed prompts, fifteen baseline generations, exact full-vocabulary first logits, raw token/text/EOS parity, source-frame/native-packing parity and fresh-cache isolation. It does not constitute full official protocol admission, official benchmark performance, short-prefix support, audio support or cross-subject cache admission. The calibrated branch is not admitted by this baseline-only receipt.

The next research candidate is an order-sensitive residual over frozen dense visual features before historical pooling. Compare a freshly continued F, an ordered branch T and a parameter/FLOP-matched symmetric branch S from the same authenticated continued-F checkpoint. Source, training migration and meaningful A100 checks must be ready before launching this new training. Its novelty and benefit remain unestablished.
