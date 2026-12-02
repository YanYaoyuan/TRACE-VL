# Official clip production: implementation boundary and next admission

The existing source census is complete; the official input clips are not yet
produced. Keep the full released population: 1,640 parents, 1,468 MC decisions,
1,567 FAR polls, 644 sources and 3,035 total decisions. The annotation SHA256 is
`dc4a90daf26764dc8ab8b228ea4af864ba2ea50c2833ead8c9af6573f78ccf97`.

## Exact upstream behavior

The pinned upstream [chunker](https://github.com/JoeLeelyf/OVO-Bench/blob/c34093f9a072d93f9e1c6b923446dfba71f4528e/utils/chunk_videos.py)
opens `VideoFileClip(source)`, reads `video.duration`, computes
`min(ceil(annotation_time), video.duration)`, takes `video.subclip(0, end)` and
calls `clip.write_videofile(output_path)`. FAR repeats this for every original
poll. MC uses the original parent ID; FAR appends the original poll index.

Its early `if not task in FORWARD_TASKS: continue` makes the later MC branch
unreachable. A complete producer must remove that early skip and retain both
branches. Its `exists` branch only prints a message and then still writes;
replace that with verified immutable-output reuse or an explicit refusal to
overwrite. These are documented control-flow corrections, not new cutoffs or
question selection.

## Source and encoded clocks

The census uses measured video-stream duration and original source frame PTS.
MoviePy uses its own reader/container-duration/FPS policy and re-encodes the
prefix. These are different clocks. In particular, variable-rate inputs can be
resampled to a constant output rate, and encoded duration can be rounded to a
frame boundary. A simple `clip_pts = source_pts - first_pts` assertion is not an
adequate validation of this transformation.

The upstream script does not pin MoviePy, ImageIO FFmpeg, encoder version or
the runtime defaults of `write_videofile`. Consequently, an exact reproduced
environment cannot be invented from the script. The new producer must record
the selected dependency/binary/configuration identities and validate its actual
behavior; it may claim the upstream **prefix and re-encoding procedure** with
documented environment choices, not bit-identical author clips.

The existing native-runner engineering producer uses a TRAIN fixture and a
versioned FFmpeg transform. Its success is useful model-interface evidence; it
does not admit MoviePy official clips. Reusing its output transform under an
"official" name would skip the unresolved protocol question.

## Small, concrete next admission

1. Run the two-source diagnostic. Inspect privately whether the holds concern
   the decoder, null output muxer, or original source timestamps. Preserve all
   old evidence. Any correction receives a new source/policy version and an
   explicit receipt; no automatic hold waiver is included here.
2. Pin the actual installed MoviePy reader/writer and the FFmpeg executable
   that it invokes. Record FPS, reader duration, video-stream duration,
   container/audio durations and rotation behavior separately.
3. On bounded TRAIN fixtures, exercise CFR, VFR, nonzero source PTS, audio
   longer than video, and a cutoff between frame times. Use the literal
   MoviePy prefix operation, bounded encoding threads and an isolated output.
   Demonstrate output frame selection/clock behavior against the actual reader
   before using evaluation videos. Resource-related writer arguments are
   recorded rather than silently presented as original defaults.
4. A proper clip receipt binds original source bytes, unchanged annotation
   time, requested ceil cutoff, MoviePy-clamped endpoint, dependency/encoder
   identity, encoded clip bytes, encoded PTS/frame count, complete independent
   decode and enough actual usable frames. If source-to-output correspondence
   is ambiguous, hold the affected clip. Never synthesize repeated evidence to
   satisfy the native four-frame minimum.
5. Update the model-input clock contract using that evidence. The current
   adapter's `qualified_observation_end <= requested_ceil_seconds` must be
   assessed against measured encoded-clock rounding; do not just relabel
   encoded clip duration as source duration. The original annotation instant
   remains separate and unchanged.
6. Produce all 3,035 actual clips with a small CPU worker count, immutable
   source/decision bindings and resume validation. Report every held clip in
   the full denominator. Only then admit the exact full prompt/generation/
   scorer path, training-source exclusions and complete official evaluation.

The handoff now includes an actual literal-MoviePy producer and six-case
synthetic clock admission. They are authored, not runtime-admitted. The producer
holds specific unsupported/error cases without suppressing their decisions and
can advance the 642 qualified sources while preserving two pending sources.
Dependency inspection and the synthetic admission precede an eight-clip cost
measurement; full re-encoding is not launched by source preparation alone.

The MoviePy 1.0.3 reference implementation confirms [iterator scheduling](https://github.com/Zulko/moviepy/blob/v1.0.3/moviepy/Clip.py),
[writer defaults](https://github.com/Zulko/moviepy/blob/v1.0.3/moviepy/video/VideoClip.py)
and [reader FPS/timestamp behavior](https://github.com/Zulko/moviepy/blob/v1.0.3/moviepy/video/io/ffmpeg_reader.py).
The actual installed versions and source bytes are bound independently during
admission; these reference links do not assert installed-package identity.
