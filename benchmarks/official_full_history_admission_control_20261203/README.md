# Finite official-runner TRAIN admission bootstrap

Source-only handoff. The author performed AST/hash inspection only: no tests,
package or model imports, media processing, remote calls, A100 execution or
commits. This new directory does not edit either frozen runtime or CPU stager.

Root executes the exact committed controller bytes on A100:

```bash
/data/yyy/TRACE-VL/.venv/bin/python -B EXACT-COMMITTED-controller.py --commit EXACT40HEX
```

It reads files with `git show` from `/data/yyy/TRACE-VL`, verifies each source
manifest, stages the frozen runtime, parallel MoviePy producer and this control
package under `/data/yyy/tracevl-official-full-history-admission-20261203-001`,
and returns a detached worker PID. It does not change the checkout. The default
worker output is `/data/yyy/tracevl-runs/official-full-history-admission-control-20261203-001`.
Optional `--stage`, `--out`, and `--cpu-control` take explicit isolated paths.

The finite worker sequence is:

1. Run the frozen runtime's four stdlib contracts using the existing model
   Python, empty CUDA visibility, and a cleared inherited Python/venv path.
2. Discover an actual completed six-case clock receipt in the existing CPU
   controller output, requiring the exact committed producer/core/admission
   source identities, MoviePy1.0.3 runtime, tools and library hashes. A ready
   receipt is reused immediately; waiting is bounded at one hour. Incomplete
   writes are never accepted, and different simultaneous matching receipts
   require review rather than arbitrary selection.
3. Verify the existing held-policy clock receipt at its fixed path and raw SHA
   `68bf8fa04c61f2dff904a1400122ced2cfbfd95235ec8475ab7b92782bca79b4`.
   Freeze a new external `OUT/runtime-config.json` containing both allowed
   clock hashes. No frozen protocol/source file is changed.
4. Use the admitted isolated MoviePy environment002 and exact unchanged core
   to produce an eight-second-or-reader-clamped prefix from the existing
   TRAIN fixture. Outputs stay in `OUT/TRAIN-input`; timeout is30minutes.
5. Invoke the new runtime's actual GPU0 admission for `full_full`, `grid_full`,
   and `original4b_full`, sequentially. It authenticates complete final256
   models and direct/cold/warm native behavior; timeout is one hour. No
   benchmark annotation, inference or scoring is launched by this controller.

CPU commands use empty CUDA visibility, `/usr/bin/ffmpeg` for both MoviePy
selectors and one-thread CPU defaults. Model commands also set
`USE_HUB_KERNELS=NO`, offline Hugging Face flags, and GPU visibility0 only.
The existing runtime admission checks that the four A100s are initially idle.
No dependency installation, network, unrelated process signal or restart occurs.

`OUT/status.json` gives bounded phase/PID/pass/failure updates. Exact commands,
logs, captured PID/start-time/process-group identities and full errors stay in
`OUT/private/`; anonymous final evidence is
`OUT/export/admission-control-receipt.json`. The actual model admission is
`OUT/model-admission/admission-receipt.json`. Child commands have isolated owned
process groups and bounded cleanup, including FFmpeg descendants. Locks and
immutable launch/start receipts prevent duplicate workers and automatic retries;
an interrupted attempt requires inspection or a new explicitly isolated root.

Success ends at **TRAIN engineering admission**. It does not start benchmark
production, compose3035 inputs, run official benchmark models, inspect quality,
or promote anything automatically.
