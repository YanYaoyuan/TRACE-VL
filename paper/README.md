# TRACE-VL manuscript workspace

This is an English working manuscript, not a submission-ready paper. The user has assigned the complete model, experiment and manuscript work to this agent; progress does not depend on another developer's reply.

- `main.tex`: editable manuscript. Completed diagnostic observations are separated from the candidate method and pending experiments.
- `references.bib`: primary-source references; no unverified leaderboard values are copied into comparison tables.
- `claims.json`: claim status and supporting artifacts.
- `execution.md`: remaining model/data/evaluation work, in execution order.

No paper template or venue deadline has been assumed. A six-page local PDF preview (`output/pdf/TRACE-VL_working_draft_20261129.pdf`) has been compiled from the LaTeX, rendered and visually checked. That preview predates the completed role, timed-supervision and OVO development experiments; the current LaTeX includes both completed results. Generated previews are local artifacts rather than tracked repository files. The manuscript contains explicit pending fields for the learned writer and official results rather than invented successes. Official benchmark evaluation, a successful method comparison, and replication remain outstanding.

The existing result records under `docs/complementary_memory/results/` are the source of completed numeric observations. Cross-role intervention launch and CPU/data audit receipts are retained separately under the workspace's `DOC/experiment-reviews/independent-model-20261129/`. No benchmark test labels are used to create training supervision.

The latest two completed experiments and independent verification are recorded in [the results note](../docs/complementary_memory/completed_reader_experiments_20261129.md). Neither establishes a new memory-method improvement.

The completed [OVO generative development table](../docs/complementary_memory/ovo_generative_results_20261130.md) covers674questions and8,088generated answers. It shows no incremental Reservoir64 gain at the same read policy; oracle routing headroom is labelled as an upper bound. The existing PDF preview predates this table.
