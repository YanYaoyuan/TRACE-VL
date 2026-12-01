# Prior-art boundary for the running calibration pilot

The experiment remains frozen. This review changes the claim boundary, not
its architecture, training or analysis.

| Primary source | Relevant precedent | Current comparison |
|---|---|---|
| [EditText v2, Eq.14 and Appendix B.4](https://arxiv.org/html/2611.32134v2#S3.SS3) | Same partition-mass-preserving redistribution and weighted-value residual added to native attention | Apply the existing operations to historical video keys using a learned physical-age bias |
| [RAVE v4, Section 5](https://arxiv.org/html/2605.18359v4#S5) | Learned native visual-logit corrections from pre-RoPE features | Query/age parameterization rather than its content-pair gate; our ordinary-bias arm is not a full RAVE reproduction |
| [CAPD v2, Eqs.10–12](https://arxiv.org/html/2609.34581v2#S3.S5) | Temporal-group attention calibration and teacher-policy distillation | Its global normalization differs from holding historical mass fixed; our module uses direct QA supervision |

Do not claim a first conservation operator, first native visual-logit bias,
first temporal calibration or first zero-initialized adaptation. The matched
pilot can establish whether this video adaptation helps the tested setting.
A publishable contribution still requires measured gains, appropriate stronger
comparators and complete public evaluation.

`sources.json` records the reviewed primary versions and authors;
`references.bib` provides the three closest citations. Root also checked their
primary HTML methods directly. No pending quality results informed the review.
