# SwanLab sidecar for the ongoing paired 16K run

This separate CPU process reads the existing `train/{capacity,protected}/metrics.jsonl`,
`run.json` and training `status.json`. It never imports TRACE modules, restarts a
trainer, changes its files, uses CUDA or edits the frozen proposal. No authoring-PC
project import, test, SDK execution or cloud call has been run.

Only an explicit finite numeric allowlist is logged: loss, learning rates,
gradient/update norms, token counts, batch sizes, durations, allocator peaks and
cache counters. IDs, questions, answers, media paths, schedule hashes, weights,
environment variables, source files and raw logs are never sent. Numeric config
is also allowlisted. Terminal capture, all environment/hardware/runtime/package/
Git probes and SDK hardware monitoring are explicitly disabled and checked before
`init`. `public=False` is supplied; an existing project's visibility is unchanged.

`--gpu-telemetry` optionally samples only GPU index, utilization, used/total memory
and power with `nvidia-smi` (10-second timeout, at most once per 30 seconds). It adds
a snapshot only to the newest live update and never to historical backfill. This
is whole-GPU telemetry, including other processes, not per-training-job utilization.
A failed sample is a local warning and does not interrupt scalar upload.

## A100 prerequisites and start

Use the existing `/data/yyy/TRACE-VL/.venv/bin/python` and authenticated SwanLab
0.10.5 SDK. Authentication comes from the existing SDK login or `SWANLAB_API_KEY`
in the process environment. SDK credentials are normally stored under
`~/.swanlab/.netrc`; if authentication exists only in the repository-local
`.swanlab/.netrc`, set `SWANLAB_ROOT` to that `.swanlab` directory before starting
from the dedicated monitoring directory. `SWANLAB_DEBUG=false` is forced to avoid
SDK credential debug output. Do not put a key in an argument, source file or log.
The default cloud target is personal project `trace-vl-core`. An organization can
be selected with `--workspace NAME`. The two arms have independent runs under
one group, `protected-state-16K-20261207`.

First perform these bounded checks on A100; neither makes a cloud call:

```bash
/data/yyy/TRACE-VL/.venv/bin/python -B /data/yyy/TRACE-VL/research_tools/swanlab_sidecar_20261207/monitoring/sidecar.py \
  --run-root /data/yyy/tracevl-runs/protected-state-scale20k-20261207-001 \
  --state-dir /data/yyy/tracevl-runs/protected-state-scale20k-20261207-001/monitoring/swanlab \
  --sdk-check-only

/data/yyy/TRACE-VL/.venv/bin/python -B /data/yyy/TRACE-VL/research_tools/swanlab_sidecar_20261207/monitoring/sidecar.py \
  --run-root /data/yyy/tracevl-runs/protected-state-scale20k-20261207-001 \
  --state-dir /data/yyy/tracevl-runs/protected-state-scale20k-20261207-001/monitoring/swanlab \
  --inspect-only
```

Start the independent backfill and tail process from a dedicated monitoring
working directory. The state directory must be outside either trainer's output
subdirectory. Both arms are selected by default; a future arm waits until its
`run.json` exists.

```bash
mkdir -p /data/yyy/tracevl-runs/protected-state-scale20k-20261207-001/monitoring/swanlab
cd /data/yyy/tracevl-runs/protected-state-scale20k-20261207-001/monitoring/swanlab
nohup /data/yyy/TRACE-VL/.venv/bin/python -B \
  /data/yyy/TRACE-VL/research_tools/swanlab_sidecar_20261207/monitoring/sidecar.py \
  --run-root /data/yyy/tracevl-runs/protected-state-scale20k-20261207-001 \
  --state-dir /data/yyy/tracevl-runs/protected-state-scale20k-20261207-001/monitoring/swanlab \
  --project trace-vl-core --gpu-telemetry \
  > sidecar.private.log 2>&1 < /dev/null &
```

The controller/training environment does not need changing. `--once` uploads
currently available rows and exits; omitting it follows until both arms finish.
`--max-seconds N` bounds a follow invocation. URLs and scalar upload progress are
written to `monitoring/swanlab/{arm}/status.json`; no raw training data is included.

## Restart behavior and limits

Each arm holds its own file lock and keeps a stable 21-character cloud run ID.
Re-running the same command resumes that run and skips locally committed steps.
Every 32 updates or 60 seconds the SDK session finishes, draining its persisted
queue; only then is the local finished-through-update state committed atomically.
An abrupt interruption may replay the last uncommitted steps at the same cloud
steps, rather than creating another experiment. This is retry-safe step addressing,
not a claim of server-confirmed exactly-once delivery; the SDK spool and cloud URL
remain the place to verify remote arrival.

A trainer checkpoint resume can temporarily truncate/rewrite its metrics file;
the sidecar waits and checks that previously logged scientific scalars reproduce.
Durations and cache counters may differ across resumed invocations. If scientific
values change at a published step, the sidecar stops uploading instead of silently
replacing the record. Any SDK or sidecar failure affects only monitoring. It emits
a fixed generic error and catches the exception to prevent an SDK exception hook
from uploading a traceback.

Compatibility references: [SwanLab 0.10.5 probe settings](https://github.com/SwanHubX/SwanLab/blob/v0.10.5/swanlab/sdk/internal/settings/probe.py),
[terminal settings](https://github.com/SwanHubX/SwanLab/blob/v0.10.5/swanlab/sdk/internal/settings/terminal.py),
[resume and online-error behavior](https://docs.swanlab.cn/en/api/py-init.html).
