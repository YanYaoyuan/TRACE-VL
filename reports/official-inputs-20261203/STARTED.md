# Official OVO preparation started — 3 December 2026

The new CPU-only queue actually started on A100 at **12:16:40 China time**
from exact source commit `a5ac4322fcb08c0253f6f8c4db295a17a03adb9a`.
Tracked launch `trace-official-cpu-launch-20261203-b3` completed with exit0;
subsequent independent status requests verified the child phases.

All **7 controller contracts and 12 producer contracts passed on A100**.
The fresh six-case CFR/VFR MoviePy admission also passed with receipt SHA
`ab2d6888c2c235b3d97564b7ab762adb03a1ff3b18d4636f955bb89ceb7ec6f2`.
The immutable clip core and admission source remain byte-identical to the
previous package. No tests, project imports, media or models ran on the
authoring PC. See the [anonymous execution evidence](parallel-started.json).

The detached controller PID is3443290; producer child PID3445585 entered the
sample phase. This phase requests16 worker slots but selects only8 new clips,
so it cannot measure16-way or32-way throughput. The full3,035 denominator
remains3,033 ordinary decisions plus2 unchanged original source holds.
Outputs and private attempts go to the dedicated NAS root; old clips and
receipts are preserved. The producer has700GiB start/200GiB reserve guards,
distinct singleton CPU affinity and owned worker cleanup/timeouts.

At the first12:17 observation the producer phase was active and its media
status file was not yet present. No actual clip completion or throughput is
claimed from that observation. Source binding and the3,033 per-clip jobs are
prepared before live production status is first published. Root must review
the actual8 completed clip receipts and resources before explicitly starting
the separate32-worker full phase. This queue does not automatically expand.

The new official model runtime is source-reviewed and committed, but its
TRAIN-only actual model admission is pending. The full encoded-input
composition and all official model scores are also pending. These engineering
checks are not benchmark-quality results.
