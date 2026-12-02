# Candidate status — 2 December 2026

**Completed, no scale-up:** all three final-256 checkpoints and six complete development evaluations finished at 03:33 China time on 2 December. NExT-QA F/T/S strict accuracy is 83.08/82.17/82.74%; OVO is 57.12/55.64/58.01%. Both primary NExT NLL contrasts are significantly unfavorable to T; strict-accuracy differences are not established. The RT accuracy guardrail also fails to establish retention. See the [completed result](../../reports/ordered-visual-20261201/COMPLETED_20261202.md). The source module and earlier readiness statements below are historical; they do not describe the completed integration.

**22:13 China time update:** the integrated F/T/S engineering runs and independent four-rank audit passed; the autonomous full-training queue is now running T at update 2/256, followed by S/F and six complete development evaluations. See the [execution record](../../reports/ordered-visual-20261201/STARTED_20261201.md). Benefit and novelty remain unestablished. The source proposal and early preparation status below are retained as historical records.

The isolated ordered/symmetric visual-value module passed all **17 CPU tensor contracts on A100**, in 0.990 seconds of test time. The proof binds source manifest `075e63954d95bfe98f96e37f4f453a9b867d3f0c8ab6cf8ffc8af21359b6b9b2`. No project tests, model imports or model execution were performed on the authoring PC.

This is a proposed replacement for the ineffective attention-calibration recipe. It changes historical values before the existing spatial pooling, preserves native recent blocks and token/position budgets, and keeps the vision tower frozen. The draft contract compares a newly continued F, ordered T and same-capacity symmetric S from the same audited continued-F checkpoint.

**Full training has not started.** Integration into the existing trainer, new parent/cache/source admissions, real native-QA gradient and checkpoint checks, and four-rank execution remain necessary. This isolated proposal is not a trained architecture, a method-quality result or an established novelty claim. Development cohorts and training curriculum have been reused; future independent evaluation must disclose that exposure.

The source README and manifest describe the frozen authored proposal. The A100 result is recorded separately in `a100-cpu-proof.json`; the current training-readiness field remains false.
