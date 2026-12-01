# CPU-only full OVO source qualification — source prepared, not executed

This source closes the stat-only inventory gap for the pinned release: all **644 source videos**, all **1,640 annotation parents**, and all **3,035 expanded decisions** remain in the census. It authenticates the annotation SHA256 and Git blob through the existing pinned protocol adapter, which also authenticates upstream prompt/chunker/scorer blobs and exact task counts. The README headline of 3,100 is not used to pad or truncate this release.

No model, CUDA, scoring, clip production, broad NAS scan, download, or archive extraction is implemented. This is source feasibility evidence; it does not admit official input clips or an official runner.

## What runs on A100 CPUs

Two workers by default (allowed: two, three, or four), with one decoder thread per subprocess, read only annotation-addressed files below the supplied source root. For each source they:

1. Record stable device/inode/size/mtime/ctime and compute its complete byte SHA256.
2. Run bounded `ffprobe` over the full selected video stream. Frame PTS are integer best-effort timestamps multiplied by the exact rational time base; duplicates, decreasing/missing PTS, empty video, invalid geometry, or a duration that fails to bound the last frame cause a hold.
3. Independently decode that stream with `ffmpeg -xerror` into the null sink and require completed progress with a frame count equal to the probe frame count. Error output also holds the source. No decoded frames are written to disk.
4. Rehash the full source bytes after decoding and require the same file stat. Tool binary hashes, full version-output hashes, protocol/code hashes, metadata pins, and source bytes/stat bind each unit.

Each unit contains private command logs, PTS, and a hash-sealed result. A completed unit is atomically renamed into its immutable version directory. Resume first rehashes the current source and verifies every saved unit artifact. Successful units are reused; `--retry-held` appends new attempts and never overwrites earlier evidence. Failed pre-hash/missing-file rows stay in the final denominator and can be retried. An interrupted process leaves temporary directories ignored by resume. A private run lock prevents competing invocations; workers never contend over the same source.

Each decision retains its original order, parent/poll index, source, unrounded annotation time, requested `ceil(annotation_time)`, and estimated `min(ceil(annotation_time), measured_video_stream_duration)` prefix end. Eligible source frames satisfy **0 <= normalized PTS < end**. Four actual frames are the minimum; a smaller or empty prefix is held without dropping its decision, repeating frames, or changing its cutoff. The estimate also records the independent strict `PTS <= annotation_time` count, so the two clocks cannot silently be confused. The native frame budget estimate is the largest completed pair count capped at 128 frames.

## A100-only commands

Root should stage this directory plus the existing pinned OVO adapter/upstream and inventory at the same relative paths in a fresh checkout. Do not execute this on the authoring PC. The test source uses temporary synthetic fixtures and mock mutation; no benchmark media or model is imported.

```bash
python -m unittest discover -s DOC/experiment-reviews/official-ovo-source-qualification-20261201 -p 'test_*.py'

python DOC/experiment-reviews/official-ovo-source-qualification-20261201/qualify_sources.py \
  --annotation /nas-data/vlm/data/OVO_Bench/ovo_bench_new.json \
  --source-root /nas-data/vlm/data/OVO_Bench/src_videos \
  --adapter-dir DOC/experiment-reviews/official-evaluation-preparation-20261201/ovo \
  --inventory DOC/experiment-reviews/native-path-20261201/official-asset-inventory-v2.json \
  --private-root /data/yyy/tracevl-runs/official-ovo-source-qualification-20261201/private \
  --receipt /data/yyy/tracevl-runs/official-ovo-source-qualification-20261201/export/source-receipt-001.json \
  --workers 2 --source-timeout-seconds 3600 --wall-seconds 86400
```

Use the same private root to resume after interruption. To retry sealed held units, append `--retry-held` and choose a **new** receipt filename. Changed code/tools/annotation/protocol/source-root require a new private root; changed source bytes/stat naturally produce new immutable per-source versions. A byte-identical completed run can reuse its existing receipt. Exit `2` means at least one source is held or a top-level binding gate failed; no exclusions are made. A source census can be complete while not all sources qualify.

## Privacy and resource estimates

Only the anonymous aggregate receipt may leave A100. The private root is created/chmodded to `0700`. Per-source identities, source paths, PTS maps, per-decision IDs/clock records, raw commands, and raw errors remain private. The export includes counts, population/code/tool hashes, aggregate duration/frame/byte totals, under-four/empty/clamped counts, and whole private-artifact hashes. It contains neither questions nor labels, quality scores, source addresses, or per-source hashes. Source failure reasons are sanitized codes, never exception strings from the OS or ffmpeg.

Resource estimates sum all retained decision prefixes, not unique sources. A source-rate prorated storage estimate weights each source size by prefix/video-duration; it is **not a prediction of MoviePy/libx264 output size**. The initial 46.3 GB inventory is stat-only; this run must measure/hash it rather than assume integrity. Hashing before/after plus ffprobe and independent decode involves four full source passes, so wall time must be measured after launch. No GPU-time or completion estimate is invented here.

The original upstream chunker skips non-FAR rows before reaching its MC branch. A future full-clip producer must explicitly document that correction, preserve every released decision, and separately admit the actual MoviePy-equivalent re-encoding/duration clocks. This census uses measured **video-stream** duration; MoviePy may use container duration, especially with longer audio, so this is an explicit feasibility proxy. It does not prove exact official clips, codec parity, audio synchronization, source-to-clip mapping, or post-encode four-frame coverage. Held source/prefix counts block proceeding silently; no source/decision exclusion is authorized.

## Local preparation status

Source and tests were authored only. No tests, media probe/decode, model code, or A100 operation were executed by this preparation agent. Static AST/JSON/source-manifest inspection is the only permitted authoring-PC verification.
