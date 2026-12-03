# Parallel OVO MoviePy input production — 3 December 2026

This package increases CPU parallelism and moves complete encoded outputs to
NAS. The actual clip transform and six-case CFR/VFR clock admission are
**byte-identical** to `official_ovo_next_20261202`. It does not downsample source
pixels, alter source PTS, shorten annotated prefixes, change encoding defaults
or run a model. Previous producers, clips and the separate two-held-input policy
remain untouched.

**Source prepared only:** no CPU contracts, package imports, media execution or
models ran on the authoring PC. Root stages, admits and operates A100.

## Fixed inputs and bounded resources

All 644 source records and **3,035 released decisions** remain in every status
and receipt. Exactly 642 previously qualified ordinary sources /3,033 decisions
can enter this producer. The original two held decisions stay
`pending_original_source_hold`. A later separately verified composition may use
the two already produced held-policy outputs; this producer does not waive
their original holds or copy their files into its own receipts.

| Control | Default | Accepted bounds |
|---|---:|---|
| `--workers` | 16 | Integer 1–32; at least that many distinct available logical CPUs required |
| `--clip-timeout-seconds` | 21,600 | Positive, at most 86,400 seconds |
| `--minimum-start-free-gib` | 700 | At least 700 GiB, and at least the reserve |
| `--reserve-free-gib` | 200 | At least 200 GiB |
| `--out` | `/nas-data/vlm/yyy/tracevl-official-inputs/ovo-moviepy-20261203-001` | Fresh empty or matching producer-bound output root |

Each active coordinator worker receives a different CPU from the actual
process affinity mask. Its subprocess sets and verifies singleton affinity
before encoding; it does not wrap oversubscribed slots onto the same CPU.
Writer, probe and independent decoder retain their one-thread arguments from
the unchanged core. Installed MoviePy reader defaults remain pinned; child
processes inherit that worker's CPU affinity.

The literal core still performs
`VideoFileClip(source).subclip(0, min(ceil(annotation_time), video.duration))`
followed by the same MoviePy `write_videofile` defaults and recorded resource
arguments. Each actual encoded clip must pass output frame-count, strict output
PTS, minimum-four-frame and independent full frame-MD5 decode checks. Warnings
are recorded; normal production does not retain all source RGB frames or prove
exact real-clip RGB correspondence.

Original source SHA/stat and fixed annotation/protocol/census hashes are checked.
The global source-verification lock is retained: one source hash verification
is shared per invocation, without a new cache or hashing scheduler. Frozen
outputs and existing sealed receipts are byte-verified rather than overwritten.
Attempt logs, temporary audio/video, encoded clips and receipts all stay under
the selected NAS output root, making hard-link publication local to that root.

The old eight-clip sample finished with eight qualified inputs, approximately
1.33 GB encoded output, 1,839 encoded video seconds and 8,351 wall seconds using
two workers. Its approximately 463 GB full-output extrapolation is **not an
allocation bound**. The observed local `/data` free space (~285 GB) is
insufficient for that estimate; root verified approximately 3 TB on NAS. Larger
disk guards and ongoing reserve checks protect this separate run without
deleting old data. More workers may encounter NAS or decoding bottlenecks;
no linear speedup is assumed.

## A100 admission and operator sequence

Use the admitted isolated MoviePy1.x environment and exact recorded binaries.
Run the twelve stdlib contracts on A100, then a **fresh** six-case clock
admission. The unchanged admission script hashes its neighboring producer;
the old producer's admission therefore cannot authorize this new resource
version.

```bash
CUDA_VISIBLE_DEVICES='' /path/to/isolated-MoviePy-python -B -m unittest -q test_production_contract

CUDA_VISIBLE_DEVICES='' /path/to/isolated-MoviePy-python -B admit_moviepy_clocks_a100.py \
  --out /data/yyy/tracevl-runs/official-ovo-parallel-clock-admission-20261203-001 \
  --ffmpeg /usr/bin/ffmpeg --ffprobe /usr/bin/ffprobe
```

First run a new eight-clip parallel sample, retaining the complete denominator:

```bash
CUDA_VISIBLE_DEVICES='' /path/to/isolated-MoviePy-python -B produce_official_moviepy_a100.py \
  --census-root /data/yyy/tracevl-runs/official-ovo-source-qualification-20261201-001 \
  --annotation /nas-data/vlm/data/OVO_Bench/ovo_bench_new.json \
  --adapter-dir /data/yyy/tracevl-official-protocol-prep-20261201-001/source/ovo \
  --admission /data/yyy/tracevl-runs/official-ovo-parallel-clock-admission-20261203-001/export/clock-admission.json \
  --admission-sha256 EXACT_NEW_CLOCK_RECEIPT_SHA \
  --out /nas-data/vlm/yyy/tracevl-official-inputs/ovo-moviepy-20261203-001 \
  --workers 16 --max-new-clips 8 \
  --minimum-start-free-gib 700 --reserve-free-gib 200 --clip-timeout-seconds 21600
```

Root reviews all eight actual clip receipts, resource use and affinity evidence.
Only after that parallel sample is admitted should root explicitly request
`--workers 32 --max-new-clips 0` for the complete ordinary-source population.
The worker count and resource limits are recorded per invocation and do not
change the transform or invalidate byte-verified completed clips. There is no
automatic increase to 32 workers in this producer.

The controller/stager and final cross-policy composition belong to root's
separate orchestration. Use fresh staging/control paths under `/data`; keep
production media and attempt work on NAS. Do not populate the new NAS output
root with unrelated files before its first producer binding is written. Only
owned child process groups can be stopped on timeout, reserve exhaustion or
termination. A stop signal prevents new launches and active workers drain
through bounded TERM/KILL/reap cleanup, including tool children whose Python
leader already exited. Reused leader PIDs or changed process groups are refused.
Other CPU/GPU work remains untouched.

## Receipts and limits

`status.json` reports the full denominator, pending/qualified/held counts and
requested worker count. `export/production-receipt-*.json` reports actual bytes,
frames, encoded seconds, invocation wall time and distinct worker slots. When
all 3,033 ordinary decisions qualify, phase becomes
`ordinary-source-input-clips-qualified`; all-official-input qualification stays
false because both original holds remain in the denominator.

The MoviePy reader endpoint and encoded clock differ from original source PTS
and the unrounded annotation time. Frame rounding can extend encoded duration
beyond the integer cutoff. The existing downstream runner clock-admission seam
remains unresolved by this resource change. No strict original-PTS causality,
official runner admission, full benchmark score, source exclusion or model
quality result is claimed.
