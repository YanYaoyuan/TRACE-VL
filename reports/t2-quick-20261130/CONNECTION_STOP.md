# T2 execution stopped at the user's connection boundary

2026-11-30, Asia/Shanghai. The user requested continuous experimental work until omniTerm disconnects.
The bound A100 SSH session subsequently reported `status=exited`, `interaction.state=exited` and
`Connection to 10.91.196.73 closed by remote host.` No further remote commands were sent.

## Last confirmed evidence

- A100 host: VM-96-2-ubuntu; four A100-SXM4-40GB cards were idle before launch; /data had630GB free.
- All2,418 eligible long TRAIN QAs on833 source videos were selected, preserving complete observations.
- All three arms use common authenticated Plain128 LoRA, fresh identical side readers, native128actual frames,
 256updates×16 =4,096presentations, including1,678repeats. No2fps continuous-stream claim.
- A100 CPU contracts:61passed; Ruff passed after one pre-training import-format correction.
- Runtime root: `/data/yyy/tracevl-runs/t2-quick-20261130-001`.
- Controller PID:484715; frozen release:a5c4b341779b446f89d3cd324ff919a6ee4fb17f9d76f386e5b8857994aa3383.
- Last live snapshot at Unix1796051340.3925962: stage`flow-pair`, four-rank launcher PID484973,
  output`flow/a5c4b341779b/pair`, GPU0–3 each1101MiB allocated and0%utilization.
  This indicates launched CUDA/model startup, **not a confirmed completed optimizer update**.
- Final256training and evaluation had not been observed. No architecture effect score exists in the inspected evidence.

The controller and its children were started with separate process sessions and detached stdin.
They may continue after SSH loss, but this has not been verified. Do not restart or duplicate them blindly.

## Next connection: inspect before acting

1. Discover and bind the reconnected terminal; do not reuse the exited binding/epoch.
   The native bridge is unavailable from the default sandbox here: use the already-authorized elevated CLI path.
2. Read`status.json`, launcher/flow logs, controller/child PID command lines, metrics and GPU processes.
   Determine whether the existing queue is running, held or completed before sending any new launch.
3. Inspect real4B native-parity receipts and update2 LoRA/inner-reader gradients. CPU tests alone do not certify the real run.
4. The post-completion `summarize.py` was completed locally **after the deployed release was frozen** and was not uploaded.
   The controller's final summarization call will need that explicitly hashed artifact; add it as a separate report-code release
   without rewriting the running training-source identity. No outcome-dependent modeling changes are implied.
5. Any additional evaluator tests created locally after deployment also require A100 execution. No local project tests/models ran.

Local source, launch payloads, receipts and last monitor snapshot remain in the shared workspace.
The new implementation has not yet been committed or pushed. Existing untracked output/ and tmp/ were not staged.
