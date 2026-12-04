# Official evaluation recovery — 4 December 2026

All 3,033 ordinary encoded inputs completed qualification at **10:39:58 China
time**. The 32-worker full invocation took 15h14m29s and produced 149.67GB,
640,417 encoded video seconds and 18,578,375 frames. It reused the eight admitted
sample clips and qualified all 3,025 remaining ordinary decisions. The two
original source holds remain unchanged in the source census.

The complete composition then passed at **10:56:55**, combining the 3,033
ordinary and two separately qualified held-policy inputs into exactly 3,035
sealed descriptors. No media, timestamps or benchmark decisions were removed
or rewritten during composition.

The automatic pipeline entered four-GPU full-trained/full-read inference and
saved **86 immutable raw responses**. It stopped at **11:25:03** because three
shards hit the native decoder's **180-second FFmpeg timeout** on approximately
20-minute encoded prefixes. The other two model populations had not started.
The parent stopped its owned inference children; all four GPUs were idle at
the actual11:29 inspection. No partial accuracy or NLL was read.

The recovery targets only this resource deadline. It preserves the completed
inputs, model weights, original sampler, pixel budget, FFmpeg arguments,
prompts, generation, scorer, run identities and 86 saved responses. A separate
source-bound deadline adapter is being prepared, with fresh TRAIN engineering
admission before resuming the existing pipeline. Data production and training
will not be repeated.

See the [anonymous initial evidence](initial-state.json). Source qualification
and model-quality conclusions remain separate; no complete official score is
available at this stage.

## Deadline diagnosis verified

An independent CPU-only probe of the first missing shard0 input successfully
decoded the same 1,198-second prefix in **231.26 seconds** with a 1800-second
resource deadline. Its encoded-frame audit passed for 128 selected frames,
returned as 64 two-frame blocks. No model weights or quality metrics were read.
The raw diagnostic's `selected_frames` label counts these 64 returned blocks;
the accompanying interpretation records the actual 128 audited frames.
See [actual probe evidence](long-decode-probe.json).

The new resource adapter derives the frozen sampling method's AST and changes
only two decode deadlines from 180 to 1800 seconds. Removing those keywords must
recover the exact original AST. All frozen source bytes, model weights, frame
selection and cache/run identities stay unchanged. The executable adapter and
external resource-continuation receipt record the operation explicitly.
Four CPU contracts and fresh three-subject TRAIN admission run on A100 before
continuation; no new source was executed on the authoring PC.

## Actual recovery launch

The finite resource controller actually started at **11:41:18 China time**,
PID1120298, from exact commit `7351cd09124238d1c04805aff161b012f0291a1c`.
Tracked request `trace-official-resource-launch-20261204-d7` completed exit0.
All four resource CPU contracts passed on A100.

Independent status at 11:42 confirmed GPU0 resource TRAIN admission active,
child PID1120311, with GPU0 at 66% utilization /11,773MiB. The other GPUs were
idle. Fresh admission must pass all three subjects' direct/cold/warm, raw-token,
EOS, full-vocabulary logit and 39 fresh-cache checks before continuation.
The new sidecar records the resource source, admission and original 86-file
hash baseline. The existing pipeline's held status remains historical until
the admission passes and the controller calls its unchanged main entrypoint.
See [actual recovery start evidence](recovery-started.json).

## Four-GPU continuation confirmed

All three resource TRAIN subjects passed, including 39 fresh-cache calls.
The new resource-admission receipt SHA is
`68340384fb97f5e4fc41c512b73644e84d32a55fc45aa005c6aaa382fbcc3e0d`.
The immutable resource-continuation sidecar binds that receipt, the resource
source manifest, unchanged original model/input/runtime identities and the
saved 86-response hash baseline. Sidecar SHA:
`5d849d45c16f297c355620acdc23687d3d9b617848bc82753dcd6d89de02f6ec`.

The unchanged original queue resumed at **11:45:39 China time**. Independent
tracked status at **11:46:02** confirmed
`full3035-raw-inference-full_full`, four owned inference children and GPU memory
allocated on all four cards. The 86 existing raw files were preserved; at that
early restart observation the first new answers were still pending long-prefix
decoding. No complete official score or partial quality was read.
See [actual resumed status](resumed.json).
