# Official evaluation recovery — 4 December 2026

All 3,033 ordinary encoded inputs completed qualification at **10:39:58 China
time**. The 32-worker full invocation took 15h14m29s and produced149.67GB,
640,417 encoded video seconds and18,578,375 frames. It reused the eight admitted
sample clips and qualified all3,025 remaining ordinary decisions. The two
original source holds remain unchanged in the source census.

The complete composition then passed at **10:56:55**, combining the3,033
ordinary and two separately qualified held-policy inputs into exactly3,035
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
prompts, generation, scorer, run identities and86 saved responses. A separate
source-bound deadline adapter is being prepared, with fresh TRAIN engineering
admission before resuming the existing pipeline. Data production and training
will not be repeated.

See the [anonymous initial evidence](initial-state.json). Source qualification
and model-quality conclusions remain separate; no complete official score is
available at this stage.

## Deadline diagnosis verified

An independent CPU-only probe of the first missing shard0 input successfully
decoded the same 1,198-second prefix in **231.26 seconds** with a1800-second
resource deadline. Its encoded-frame audit passed for128 selected frames,
returned as64 two-frame blocks. No model weights or quality metrics were read.
The raw diagnostic's `selected_frames` label counts these64 returned blocks;
the accompanying interpretation records the actual128 audited frames.
See [actual probe evidence](long-decode-probe.json).

The new resource adapter derives the frozen sampling method's AST and changes
only two decode deadlines from180 to1800 seconds. Removing those keywords must
recover the exact original AST. All frozen source bytes, model weights, frame
selection and cache/run identities stay unchanged. The executable adapter and
external resource-continuation receipt record the operation explicitly.
Four CPU contracts and fresh three-subject TRAIN admission will run on A100
before continuation; no new source was executed on the authoring PC.
