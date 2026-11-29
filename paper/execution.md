# Independent model, experiments and paper execution

User direction on 29 November 2026: complete TRACE-VL independently; do not wait for or delegate dependencies to other developers. Existing authorization for A100 experiments and repository delivery remains in effect. No merges or third-party coordination are required.

## Latest completed experiments

1. Full old64/final1024 role intervention completed all four cells and exact diagonal parity. Old ingestion/new query scores57/77 versus new/new55/77 at300s, but primary NLL difference−0.001866 [−0.009541,+0.006201] and paired p=.50 do not establish a gain. Ingestion swapping does not repair the180s correctness regression.
2. Matched128-source timed-supervision training completed32updates and full77-source/385-query evaluation. Added181 weak activity QAs to635 native QAs; native parameter/Adam/RNG reproduction is exact. The same55/77 Reservoir answers are correct at300s, with NLL worsening by+0.005393 [+0.000154,+0.010506]. Text-adjusted uncertainty prevents a specific-memory-harm claim. Do not expand this recipe automatically.
3. All eight evaluators exited0 and all four GPUs are released. Independent CPU verification checks2,772 receipt hashes and9,240 score vectors; all690 numeric checks agree exactly. Complete results and scope: `docs/complementary_memory/completed_reader_experiments_20261129.md`. These remain single-seed reused development diagnostics; the utility writer and official evaluation are outstanding.

## Mainline work

1. Review representative activity intervals against actual sampled video frames. Derive causal historical QA only when the chosen question/answer is justified; otherwise retain a weak annotation status. Measure text/recent/evidence dependence on a source-separated development set fixed before model scoring.
2. Pin official OVO/StreamingBench code, data, causal input and scoring contracts. Implement adapters and validate them on permitted development/synthetic inputs. Reuse the existing OVO development/final division. Evaluate fixed baselines without using the final partition for architecture tuning.
3. Train a Reservoir reader with explicit historical supervision and current-scene QA. Isolate the supervision change from the memory mechanism. Use measured throughput to freeze the training budget before a larger run.
4. Establish candidate teacher-utility headroom and a question-blind held-out ranking probe. Future answers may produce labels, but write-time features must be causal. Compare state-agnostic utility, recency and drift. Full-cache leave-one-out utility is contextual, not an additive optimal subset oracle.
5. Test the actual learned memory change against the same trained Reservoir. Confirm that state conditioning adds value and that recent perception and total resource costs are acceptable. Only validated candidates proceed to replication, official results and paper claims.

## Manuscript delivery

Write methods and experimental contracts alongside code. Keep completed diagnostics in their proper scope, replace pending result fields only with verified outputs, and rewrite the title/abstract/contributions around the final method. Finish comparison tables, ablations, limitations and reproducibility artifacts before producing a submission-ready manuscript. A failed candidate triggers a documented method revision, not fabricated success or an automatic negative-results-paper pivot.
