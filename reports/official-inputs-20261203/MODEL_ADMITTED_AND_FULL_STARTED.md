# Model runtime admitted; full input production started

Actual A100 inspection on **3 December 2026, 19:25 China time** confirmed all
eight parallel resource clips qualified and the three-subject TRAIN-only
model admission passed. No model-quality scores were read.

The sample encoded 1,839 video seconds into 55,170 frames /1,329,756,762 bytes
in 2,978.49 wall seconds, using eight actual CPU slots (16 requested with an
eight-clip limit). It preserves the full 3,035 decision denominator. This is
about 2.80× faster than the prior two-worker sample of the same eight clips;
it is not a measured 32-worker throughput result or a full-run time guarantee.
Sample admission SHA:
`3a1232ab88cb3adedbb9e38ea15d80149397f0755f7658450f8db1cc240800cd`.

All three fixed subjects—full-trained/full-read, grid-trained/full-read and
original4B/full-read—passed actual direct/cold/warm input, visual-feature,
prefix/M-RoPE, full-vocabulary first-logit, raw token/EOS and fresh-cache
checks. Each subject used 13 fresh caches. Model admission SHA:
`61fd5aa5dc247051bd7c85b8a29b61338b6520fe01d7f14b4ba9b6381204a16d`.
This establishes engineering parity on the existing TRAIN fixture, not model
quality or complete official input readiness.

Root explicitly started **32-worker full ordinary input production at 19:25:29**,
tracked request `trace-official-full-input-launch-20261203-c2`, completed exit0.
Independent status confirmed controller PID3794699 /producer PID3794700 in
`producer-full`. It reuses the exact admitted CPU source commit
`a5ac4322fcb08c0253f6f8c4db295a17a03adb9a`; the runtime admission used
`4856f806db581921bbd85ad6e4120e7078222772`.

NAS had approximately 2.96TB free at the observation. Production retains the
700GiB start /200GiB reserve guards and six-hour individual clip timeout.
The full ordinary target is 3,033 qualified decisions; the two immutable
original source holds remain separately qualified under their declared
MoviePy policy and must be composed explicitly to obtain 3,035 inputs.

The four GPUs currently have existing SFT jobs. Those jobs remain untouched;
the upcoming inference controller must wait for sufficient idle GPU resources
and complete inputs. Full composition, benchmark inference and official scores
are still pending. See [anonymous execution evidence](full-started.json).
