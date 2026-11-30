# Independent model, experiments and paper execution

User direction on 29 November 2026: complete TRACE-VL independently; do not wait for or delegate dependencies to other developers. Existing authorization for A100 experiments and repository delivery remains in effect. No merges or third-party coordination are required.

## Latest completed experiments

1. Full old64/final1024 role intervention completed all four cells and exact diagonal parity. Old ingestion/new query scores57/77 versus new/new55/77 at300s, but primary NLL difference−0.001866 [−0.009541,+0.006201] and paired p=.50 do not establish a gain. Ingestion swapping does not repair the180s correctness regression.
2. Matched128-source timed-supervision training completed32updates and full77-source/385-query evaluation. Added181 weak activity QAs to635 native QAs; native parameter/Adam/RNG reproduction is exact. The same55/77 Reservoir answers are correct at300s, with NLL worsening by+0.005393 [+0.000154,+0.010506]. Text-adjusted uncertainty prevents a specific-memory-harm claim. Do not expand this recipe automatically.
3. All eight evaluators exited0 and all four GPUs are released. Independent CPU verification checks2,772 receipt hashes and9,240 score vectors; all690 numeric checks agree exactly. Complete results and scope: `docs/complementary_memory/completed_reader_experiments_20261129.md`. These remain single-seed reused development diagnostics; the utility writer and official evaluation are outstanding.

## Latest public-task result

The OVO development table is complete:674questions/260videos,3weight configurations,4read policies and8,088generated answers. Four workers exited0 after3h14m08s. Independent tokenizer-only CPU verification reproduces333numeric checks within1.43e−14 and validates2,802receipt hashes. Same-policy Reservoir64 does not improve over Plain; dense recent observations perform better on realtime questions. Saved-answer overlap shows44Reservoir-only versus39dense-recent-only backward successes, a post-hoc complementarity clue rather than a model gain. See `docs/complementary_memory/ovo_generative_results_20261130.md`.

## Mainline work

The public-task development baseline table is delivered. The next deliverable is a validated memory-method improvement against its strong recent-frame controls. Full official task coverage and a successful learned mechanism remain outstanding.

1. Completed and independently verified: the same-frame pooled2-versus-dense2 control, original4B only, all 674 questions. Four workers exited zero after 24min54s; all 674 dense generations exactly reproduce the prior baseline. Pooling changes realtime macro accuracy from 70.04% to 61.94%, difference −8.10pp [−12.17, −4.48]; backward difference −4.49pp [−9.34, +0.18] remains uncertain. All 59 independent numeric checks agree within 1.43e−14. See `docs/complementary_memory/ovo_spatial_results_20261130.md`. No new GPU job is active. The next implementation should preserve dense recent observations and separately enable history, with an exact disabled-history fallback. This candidate is not yet implemented or validated. Keep upstream and strict scoring, declared budgets and the reserved final split.
2. Extend the pinned protocol to full OVO task coverage and StreamingBench. Check annotation revisions, actual training/media overlap and benchmark context lifecycles before claiming official scores. Do not turn a nine-task MC subset into an overall OVO result.
3. Implement one memory-method candidate after a bounded causal utility-label/ranking probe establishes usable headroom. Future answers may produce labels, but write-time features must be causal. Compare state-agnostic utility, recency and drift. Full-cache leave-one-out utility is contextual, not an additive optimal subset oracle. A modest reproducible gain under a fair budget is useful; no qualitative-breakthrough threshold is imposed.
4. Train and test that actual memory change against the same trained Reservoir, with independent source separation and current-scene retention. Replication and wider training follow measured benefit. The failed weak-caption recipe is not scheduled for expansion.

OVO streaming generation is implemented in `core_vlm/ovo_native_eval.py` and `native_generate.py`, with pinned prompts/results in `official_ovo.py`. All43 targeted A100 CPU tests and Ruff passed, including real tiny-hybrid cached/uncached generation, post-eviction query isolation and actual upstream-scorer compatibility. All12 real-model/source smoke cells passed exact native packing and cached/uncached generation checks; the full674-question development evaluation for all three weight configurations is completed and independently verified. Three additional A100 reducer tests passed. These checks are not model results. The fixed protocol and live run root are in `docs/complementary_memory/ovo_generative_baselines_20261130.md`.

## Manuscript delivery

Write methods and experimental contracts alongside code. Keep completed diagnostics in their proper scope, replace pending result fields only with verified outputs, and rewrite the title/abstract/contributions around the final method. Finish comparison tables, ablations, limitations and reproducibility artifacts before producing a submission-ready manuscript. A failed candidate triggers a documented method revision, not fabricated success or an automatic negative-results-paper pivot.
