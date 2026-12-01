# Official evaluation protocol preparation

These standalone adapters prepare official prompt, polling, coverage and raw
score handling. They do not implement or launch the video-model runner and do
not change the running native-calibration experiment. Media/clip integrity,
short-prefix support, model generation admission, training exposure and full
coverage remain required before an official result.

On A100 CPU, outside every frozen model source:

- OVO: **24 contracts passed**, including exact pinned upstream prompt/scorer
  parity, FAR poll denominators/order, missing/duplicate rejection and gold
  exclusion from model inputs.
- StreamingBench: **10 contracts passed**, including explicit context windows,
  previous-gold SQA resume, proactive polling/scoring and raw-output semantics.
- The authenticated OVO annotation expands to **3,035 decisions**: 1,468 MC
  plus 1,567 FAR polls from 644 source videos. A complete metadata plan was
  created privately on A100; no clips were created and no quality was scored.

The executed code lives at
`/data/yyy/tracevl-official-protocol-prep-20261201-001/source`.
`A100_CPU_20261201.json` contains the anonymous execution/plan receipt. Raw
annotations, IDs and detailed clip plans remain on A100. The copied Python
files match those tested on A100. Only documentation links and the additional
OVO MIT license notice were added during repository archival.

Read [OVO requirements](ovo/README.md) and
[StreamingBench requirements](streaming/README.md) before writing model adapters.
The OVO README's reported 3,100 and the pinned 3,035-decision edition must not
be conflated. StreamingBench's measured 4,500 CSV rows are not an admitted
4,500-question model run or a certified 3,500-question visual-only subset.

All checks here were CPU-only on A100 (under one second in total for the
synthetic contracts). No models, GPUs, media decoding or held-out outcome
inspection were used. No project tests or lint ran on the authoring PC.

Pinned upstream source is retained as protocol evidence with its MIT notices.
This software permission does not qualify benchmark media or change its terms.
