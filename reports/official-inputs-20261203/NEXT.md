# Official OVO inputs and runner: next execution package

The paired full/grid training experiment is complete. Preserve both final
checkpoints and the full128 readout. No extra training or full official input
production was started during this result inspection.

## Actual input readiness

The normal eight-clip resource sample completed with all eight qualified:
1,329,756,762 encoded bytes, 1,839 encoded seconds, 55,170 frames and
8,351.64 seconds of wall time with two workers. Its full-population byte-rate
extrapolation is about 463.09 GB; this is an early sample estimate, not a bound.
The separate two-held-input policy also qualified both encoded outputs, while
the original strict source census remains unchanged. The complete 3,035-input
descriptor composition has not been assembled or admitted.

At the actual 3 December resource observation, `/data/yyy` had 285.40 GB free
and `/nas-data/vlm/yyy` had 3,007.66 GB free; 82 logical CPUs were available to
the process. Use a dedicated NAS output directory for bulk encoded prefixes
and reserve local `/data` for model features and active evaluation. Check
space again before production rather than treating the sample estimate as an
allocation guarantee. See [anonymous readiness metadata](readiness.json).

## Smallest next implementation

1. Version the existing literal MoviePy producer with a bounded worker count
   instead of fixed two workers. Retain source-byte verification, per-worker
   affinity, unchanged codec/reader transform, atomic clip receipts, disk
   reserve and owned timeouts. Measure an initial parallel batch before
   raising concurrency. A producer source edit requires a new six-case clock
   admission and fresh production binding; preserve old sample outputs.
2. Compose normal and exact-two-held input receipts into exactly 3,035 original
   decision descriptors. Validate encoded bytes, integer PTS/time base, actual
   frame counts and full decode; preserve every decision and pending hold.
   Bind the compatible decoder metadata rather than renaming PTS fields.
3. Add an explicit encoded-clip-clock runner branch. Retain annotation time,
   requested ceil, MoviePy clamp and actual encoded clock separately. One real
   admitted clip exceeds its integer ceil by 0.024064 seconds because of frame
   rounding. Do not silently clamp its declared duration or pretend that
   encoded time is an affine original-source clock.
4. Add a checkpoint runtime for the authenticated full-history release and
   both final256 checkpoints. Reuse `make_native_qa`, `load_parameters`, the
   official free-text prompt/scorer and gold-free raw generation. Admit the
   runtime on existing TRAIN fixtures with direct/cold/warm full-vocabulary,
   raw-token/EOS and cache parity before model evaluation. Keep a same-input
   original backbone baseline. Complete the entire pinned official population
   before reporting a score or selecting a checkpoint by that score.

These are source-reviewed next steps, not executed new admissions or official
scores. The source/data/full-clip holds and existing benchmark denominator
remain explicit. Successful small samples do not establish the validity of
source repairs, omitted benchmark rows or changed scoring; such method changes
need their own declared protocol and evidence.
