# Finite CPU controller for parallel OVO input admission

This source-only controller runs the reviewed parallel producer's contracts,
fresh six-case MoviePy clock admission and exactly eight real clips with
16 requested workers. It then **stops**. A separate explicit full invocation
may resume the same NAS outputs with 32 workers after the saved sample has
passed. No model, GPU, package installation or network command is included.

Root stages and launches this on A100. No contracts, imports of this package,
media or models ran on the authoring PC. The seven controller contracts are
authored for A100 stdlib execution; the producer now has 12 contracts including
its owned-process cleanup regressions.

## Pinned execution environment

The subprocess Python is the existing isolated environment:
`/data/yyy/tracevl-ovo-moviepy-environment-20261202-002/venv/bin/python`.
Both FFmpeg selectors point to `/usr/bin/ffmpeg`; probe uses `/usr/bin/ffprobe`.
CUDA is cleared; inherited `PYTHONPATH`, `VIRTUAL_ENV` and `PYTHONHOME` are removed.
OMP/MKL/OpenBLAS threads are one. The known completed census, released
annotation and actual `.../source/ovo` protocol adapter are pinned in the code.
The literal clip core and synthetic admission must retain their original hashes.

The controller binds its own source manifest, the actual finalized producer
manifest and files, output roots and binary hashes in a private control binding.
Changing these refuses restart. Producer hashes are read from the finalized
staged package, including its cleanup fix; no stale pre-fix hash is embedded.

## Operator entrypoint

Run the controller's own contracts on A100 before launch:

```bash
CUDA_VISIBLE_DEVICES='' /usr/bin/python3 -B -m unittest -q test_controller
```

Root's stager launches the controller detached with these arguments:

```bash
/usr/bin/python3 -B controller_a100.py \
  --stage-dir /data/yyy/STAGED-PARALLEL-PRODUCER \
  --out /data/yyy/tracevl-runs/official-ovo-parallel-admission-20261203-001 \
  --production-out /nas-data/vlm/yyy/tracevl-official-inputs/ovo-moviepy-20261203-001 \
  --phase sample
```

The finite sample phase:

1. Runs the actual producer contracts in the producer's working directory,
   requiring exit0 and at least 12 discovered/passed tests.
2. Runs a fresh six-case clock admission in a dedicated control-root subdirectory.
   All six named CFR/VFR cases, independent decoding, frame correspondence,
   producer source hashes, runtime sources and binary hashes must pass.
3. Runs the producer with `--workers 16 --max-new-clips 8`, six-hour per-clip
   timeout, 700 GiB starting-space and 200 GiB reserve guards.
4. Accepts only **8 qualified +3,025 pending-not-run +2 original holds** across
   all 3,035 decisions. The private decision snapshot and immutable production
   receipt bytes are checked. Any child failure or other final count holds the
   controller. It never proceeds automatically to the full phase.

After sample admission, root can explicitly invoke the same command with
`--phase full`. It first byte-verifies the saved sample receipt, clock receipt,
source bindings and original eight-clip production receipt. Only then does it
run `--workers 32 --max-new-clips 0`. Full completion requires **3,033 ordinary
qualified decisions +2 unchanged original holds**; cross-policy composition
with the separately produced held inputs remains a later root-owned step.

The sample producer has a seven-hour controller deadline; explicit full
production has a seven-day controller deadline. The clip-level six-hour limit
remains independently enforced by the producer. These are finite resource
limits, not duration estimates.

## Status, recovery and limits

`status.json` and `export/events/` contain anonymous phase transitions, owned
child PIDs, exit codes and receipt/log hashes. Logs and command arguments stay
under `private/`. Successful phases publish `export/CPU-admission.json`,
`export/sample-admission.json` or `export/full-completion.json`; no raw source
IDs, questions or predictions are exported.

A nonblocking controller lock prevents duplicate live controllers. A matching
still-active owned child causes a held observation instead of another launch.
Passed sample restarts revalidate its immutable receipts and stop without
starting additional clips. Failed/partial attempts and logs are preserved.
Timeout/termination sends TERM only to the captured owned process group, allows
90 seconds for producer worker cleanup, then KILL/reaps if needed. It never
signals foreign process groups. Uninterruptible filesystem I/O can delay exit;
no unrelated CPU/GPU work is stopped.

Input qualification is not official runner admission or a benchmark score.
Original holds remain in the full denominator, and the MoviePy encoded-clock
versus source-PTS/ceil-cutoff seam is unchanged. This controller changes no
source pixels, timestamps, annotated prefix or clip transform.
