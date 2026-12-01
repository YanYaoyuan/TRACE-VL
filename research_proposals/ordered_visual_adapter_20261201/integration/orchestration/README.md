# Frozen F/T/S phase controller

Root explicitly launches this controller on A100 after reviewing the package and running its CPU contracts. This package does not modify the frozen 179-file c255 core release or duplicate its trainer. All logs, checkpoint data, raw IDs and predictions stay private on A100. Only the complete anonymous final report is eligible for export.

The fixed sequence is:

1. Authenticate unchanged c255 source and the exact reviewed launcher; wait for the complete passed v3 single-GPU receipt. Verify its exact receipt SHA, source-manifest SHA, source bytes, release, parent, three real two-update arms, initial parity, individual up/down movement and exact parameter/optimizer/RNG/full-vocabulary roundtrip.
2. Reuse root's completed T CP2 and run genuine S/F four-rank two-update flows. An existing manually launched arm is observed through its explicit manual marker/held train lock until CP2, and is never relaunched or terminated. All flows retain the full256 schedule with stop-after2 in the separate engineering root.
3. Independently audit all three serialized CP2 states on CPU: file and full/group tensor digests, exact FP32 adapter schema, finite parameters/optimizer, four RNG states, common initial LoRA, identical initial T/S parameters, complete schedule and actual per-rank QA ID order, four initial native QA parity receipts, and individual up/down movement. Rank parameter equality is enforced by the source-pinned checkpoint writer's collective digest comparison before publication. The audit explicitly does not pretend four model copies were separately saved.
4. Train full256 T, S and F serially on all four cards in the fresh quality root. Audit all three final checkpoints with the same checks. Recover only unchanged run identities; completed checkpoints are reused.
5. Evaluate the complete NExT1744 and OVO674 populations for all three models. Each population uses four GPU shards and the new feature namespace. No question subset or partial metric summary is requested. No quality report is read or generated until all six populations are complete.
6. Produce the six validated whole-population reports, then reproduce strict accuracy and option-normalized NLL from pinned manifests/raw outputs and run the fixed paired analysis. Both NExT T−F and T−S NLL95%CI upper bounds must be below0, practical T−F strict accuracy must be at least1pp, and both available OVO RT task-macro lower bounds must exceed−1pp. No RT coverage means the guardrail is unestablished and scaling is held. No BT substitution, best-step selection, threshold change or automatic scale-up is implemented.

The probe and T CP2 are already observed by root; the controller still validates their actual artifacts. `protocol.json` binds exact paths, SHA values and the preregistered criteria. The benchmark populations are reused development data, not official-protocol scores or untouched tests. Training loss values are never used as an effect headline or selection gate.

## A100 CPU checks and tracked background start

Run with the existing active environment; no model import, GPU call or media decode is needed for these seventeen orchestration contracts:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
 /data/yyy/TRACE-VL/.venv/bin/python -B -m unittest discover \
 -s /path/to/orchestration/tests -p 'test_*.py' -v
ruff check --select F,E9 /path/to/orchestration
```

The controller uses only stdlib until it starts the explicit CPU checkpoint auditor or the existing frozen GPU jobs. Every owned child has a finite deadline, stdin from DEVNULL, a private log and its own session. Only a child process group created by this controller can be terminated on failure/timeout; unrelated processes are never stopped. Every GPU batch requires all four physical A100s free. The controller waits briefly for just-finished CUDA cleanup, and otherwise holds if other compute occupies a GPU.

Root may start the controller in a single tracked command after CPU checks pass. Use an explicit supervisor with stdin disconnected, stdout/stderr in a private root-owned log and a new session, and record its PID/source manifest SHA before returning control. The program starts no work merely by import.

```python
# Execute on A100 only, by root, after successful CPU checks.
import os, pathlib, subprocess
source = pathlib.Path('/path/to/orchestration')
log_path = pathlib.Path('/data/yyy/tracevl-runs/ordered-visual-controller.private.log')
with log_path.open('ab', buffering=0) as log:
    process = subprocess.Popen(
        ['/data/yyy/TRACE-VL/.venv/bin/python', '-B', str(source/'controller.py')],
        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True,
        env={**os.environ, 'CUDA_VISIBLE_DEVICES':'', 'PYTHONDONTWRITEBYTECODE':'1'})
# Persist process.pid, actual source-manifest SHA and log location privately.
```

`controller-status.json` reports phase/arm/count completion without partial scores. `controller-binding.json` pins controller sources, protocol, paths and c255 source identity; restart refuses changed bindings. Failure leaves a held status and private traceback. A successful run writes the anonymous `final-report.json` only after all three CP256 and all six complete cohorts. No extra user approval or manual terminal input is requested between phases.
