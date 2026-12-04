# Deadline-only continuation of the admitted official evaluation

The old complete-input pipeline stopped after86 `full_full` raw responses
because decoding a long encoded prefix exceeded the existing180-second FFmpeg
subprocess deadline. All3035 qualified inputs already exist. This package
changes **only that decode deadline to1800 seconds**, then resumes the same
three-subject pipeline. No model, input, prompt, frame/pixel budget, FFmpeg
command, cache key, run ID, generation, scorer or checkpoint changes.

All new work is confined to this directory. The frozen181 model sources,
official runtime, old source manifests/admissions, composed inputs, old86 raw
responses and caches are preserved. No old source file is edited. Authoring
is source/AST/hash only; no local tests, imports of project/model packages,
models, media, remotes or commits ran. Four stdlib contracts are authored for
A100 execution.

## Exact mechanism and provenance

`deadline_adapter.py` reads the byte-authenticated frozen `Runtime.sample` AST.
It adds `timeout=1800` at exactly the two existing `data.decode_observation`
calls, one direct and one inside the cached decoder. Removing those two
keywords must reproduce the original entire method AST exactly. The derived
method retains its original runtime globals and nested closure. A subclass
uses it without any global monkeypatch or change to the model-data function;
the original authenticated decoder still has its180-second default.

The subclass appends `decode_resource_provenance` to its runtime proof. New raw
responses therefore explicitly record this resource continuation; old responses
retain their original proof. It does not pretend all responses used one timeout.
Sampling, encoded-clock/PTS checks, pixels65536, full native tokens and cap128,
official prompts, raw8 generation and reusable dense features are unchanged.

Executable `model_python.py` has the actual model-environment shebang and is
chmod0700 during staging. It accepts only the old `-B` invocation of the exact
frozen `admit.py` or `run_benchmark.py`, replaces that script's Runtime class
in its own process, and calls the original main with unchanged arguments.

## A100 sequence

Root extracts the exact committed `controller.py` bootstrap and runs:

```bash
/usr/bin/python3 -B EXACT_COMMITTED_BOOTSTRAP.py --commit FULL_40_HEX_COMMIT
```

The bootstrap fetches/stages only this new exact-commit package, verifies all
old source/admission/input pins, runs the four A100-only stdlib contracts,
sets executable permission and detaches a finite worker. Defaults:

- Stage `/data/yyy/tracevl-official-decode-deadline-20261204-001`.
- New evidence `/data/yyy/tracevl-runs/official-decode-deadline-20261204-001`.
- Original stage/output remain the `official-full-evaluation-20261203-001` roots.

The worker locks the original queue while preparing the resource admission;
requires its old owned-child list empty; snapshots all86 existing rawfile
hashes without reading quality; waits for all four GPUs to be idle/free30GiB;
then runs the unchanged TRAIN admission through the resource wrapper into
fresh `resource-admission/`. All three subjects must pass their four cases and
13 fresh-cache events each (39 total), plus exact per-subject resource proof.
The existing model admission is never overwritten or replaced.

It writes an immutable external resource record and an old-output sidecar at
`resource-continuations/decode-deadline-20261204-001.json`. It then imports the
unchanged old pipeline, substitutes only its `MODEL_PYTHON` executable value,
and invokes the same old stage/output. All old run IDs remain fixed; existing
responses/features use the original immutable resume checks. All3×3035 raw
populations are still required before the original scorer. Original86 hashes
are verified before admission, before resume and after completion/failure.

No quality is read during admission or recovery; no retraining, new baseline,
row exclusion, response rewrite or parity relaxation is introduced. Admission
on the existing8-second TRAIN fixture tests integration, not the eventual
duration of every long benchmark decode. Another resource timeout still holds
the unchanged population. GPU waiting is bounded7days; TRAIN admission2hours;
remaining pipeline bounds/owned-process cleanup stay unchanged. Existing GPU
work is never stopped. Status and errors live in the new evidence root; old
pipeline progress/scoring retains its existing output locations.
