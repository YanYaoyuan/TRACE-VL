# Independent model, experiments and paper execution

User direction on 29 November 2026: complete TRACE-VL independently; do not wait for or delegate dependencies to other developers. Existing authorization for A100 experiments and repository delivery remains in effect. No merges or third-party coordination are required.

## Running now

1. Inference-only old64/final1024 role intervention, rooted at `/data/yyy/tracevl-runs/reader-role-intervention-3388f63-001`. CPU tests and the saved-result reducer are checked before full-source diagonal parity; only then are four A100 workers admitted for the two cross-role cells. Primary is 300s Reservoir NLL; no partial quality decisions. Original runs are immutable. Estimated full inference 2–3h after preparation, with a six-hour supervisor ceiling.
2. Completed strict CPU audit, fixed eight-source visual inspection, revised speech-content filtering and preparation of1,395 weak activity-caption auxiliary QAs,6,477 total mixed QAs across the unchanged1,024 sources.658 A100 tests and full Ruff passed. See `docs/complementary_memory/timed_activity_supervision_20261129.md`. Visual grounding remains unverified; the matched128-source supervision pilot adds181 auxiliary QAs to635 native QAs with88 historically supervised sources. Bounded-memory concurrency with the owned role evaluation is permitted; native parameter/Adam/RNG reproduction precedes the mixed update and full continuation. Co-running timings are recorded separately.

## Mainline work

1. Review representative activity intervals against actual sampled video frames. Derive causal historical QA only when the chosen question/answer is justified; otherwise retain a weak annotation status. Measure text/recent/evidence dependence on a source-separated development set fixed before model scoring.
2. Pin official OVO/StreamingBench code, data, causal input and scoring contracts. Implement adapters and validate them on permitted development/synthetic inputs. Reuse the existing OVO development/final division. Evaluate fixed baselines without using the final partition for architecture tuning.
3. Train a Reservoir reader with explicit historical supervision and current-scene QA. Isolate the supervision change from the memory mechanism. Use measured throughput to freeze the training budget before a larger run.
4. Establish candidate teacher-utility headroom and a question-blind held-out ranking probe. Future answers may produce labels, but write-time features must be causal. Compare state-agnostic utility, recency and drift. Full-cache leave-one-out utility is contextual, not an additive optimal subset oracle.
5. Test the actual learned memory change against the same trained Reservoir. Confirm that state conditioning adds value and that recent perception and total resource costs are acceptable. Only validated candidates proceed to replication, official results and paper claims.

## Manuscript delivery

Write methods and experimental contracts alongside code. Keep completed diagnostics in their proper scope, replace pending result fields only with verified outputs, and rewrite the title/abstract/contributions around the final method. Finish comparison tables, ablations, limitations and reproducibility artifacts before producing a submission-ready manuscript. A failed candidate triggers a documented method revision, not fabricated success or an automatic negative-results-paper pivot.
