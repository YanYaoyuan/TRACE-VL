# Finite complete official OVO evaluation pipeline

This new package stages the frozen official full-history runner, complete-input
composer and its own sources from one exact Git commit without changing the
checkout. It performs no LoRA training or architecture change. Current full32
CPU production and all existing GPU tasks remain independently owned.

Authoring was source/AST/hash inspection only: no local tests, project/model
imports, media, A100 commands, remotes or commits were run by the author.
Six stdlib contracts are authored here; seven belong to the composer. They
execute only on A100 before the detached finite worker starts.

## Fixed prospective sequence

1. Verify the actual previously passed model admission (`61fd5aa5...`), its
   control receipt (`e73490e9...`), external protocol (`aaea8fa6...`), staged
   runtime package and current CPU-controller binding. Full SHA values are
   compiled in `pipeline.py`. No default/empty-clock protocol is substituted.
2. Wait at most seven days for the bound full32 CPU completion: exactly3033
   qualified ordinary decisions plus both original holds, with no exclusions.
   A held producer/controller or terminal missing completion receipt stops this
   pipeline without touching that producer. No partial input composition.
3. Run the separate composer against NAS ordinary outputs and the existing
   two-held-policy outputs. Require `input-composition/inputs.private.json` and
   `export/composition-receipt.json` to bind all3035 original decisions.
4. Wait for **all four A100s** to have no compute applications and at least
   30GiB free each. Existing `train_stage0_lora_sft.py` or any other unowned
   process is never stopped, signaled or preempted. Check again between subjects.
5. Run four owned shards for each fixed subject, serially:
   `full_full`, `grid_full`, `original4b_full`. Existing raw units are left to
   the unchanged runner's resume checks. Prefix cap128/min4, pixels65536,
   native full tokens, gold-free official prompts and raw greedy8 are unchanged.
   Shared dense-vision features are local to this output's `features/` root.
   Shard0 publishes the shared exact run identity first; only after its complete
   bound3035-ID marker is readable (maximum120s) do shards1–3 start, retaining
   GPU assignments1–3. This avoids changing the frozen runner's shared writer.
6. Only after all three×3035 exact raw filenames/run identities exist, call the
   unchanged frozen `score_complete.py`. This package does not implement a new
   scorer, read partial answers or compute incremental quality.

The seven-day dependency deadline starts with this worker and covers waiting
for CPU inputs and free GPUs. Composer timeout24h; each four-shard subject has
a seven-day bound; final scorer one hour. Status updates during waits and owned
phases occur about every30s. These are finite limits, not runtime predictions.
Feature-disk start guard160GiB, ongoing reserve80GiB. Lower free space holds
the pipeline and stops only its own active groups; nothing is deleted.

## A100 exact-commit entry point

Root places the exact committed `stage_a100.py` in a dedicated bootstrap file,
then invokes it with the full40-character source commit:

```bash
/usr/bin/python3 -B EXACT_BOOTSTRAP.py --commit FULL_40_HEX_COMMIT
```

Defaults:

- Stage `/data/yyy/tracevl-official-full-evaluation-20261203-001`.
- Output `/data/yyy/tracevl-runs/official-full-evaluation-20261203-001`.
- CPU control `/data/yyy/tracevl-runs/official-eval-cpu-20261203-001`.
- Ordinary outputs `/nas-data/vlm/yyy/tracevl-official-inputs/ovo-moviepy-20261203-001`.
- Held outputs `/data/yyy/tracevl-runs/official-ovo-held-moviepy-inputs-20261202-001`.
- Model/config control `/data/yyy/tracevl-runs/official-full-history-admission-control-20261203-001`.

The stager fetches only the exact commit if absent, verifies each manifest/file,
runs A100-only stdlib contracts and detaches one worker. Repeating a completed
launch prints its existing launch record; it never silently launches a second
worker. A partial launch requires review. Worker locks and exact `/proc` command
checks refuse to duplicate live previous children. After root inspects a failed
attempt, the identical staged worker can explicitly resume with:

```bash
/usr/bin/python3 -B STAGE/benchmarks/official_full_eval_pipeline_20261203/pipeline.py \
  --stage-root STAGE --out OUT
```

Only captured sessions created by this pipeline are eligible for bounded
TERM/KILL/reap. A stop signal is observed in polling/waits. Reused PID or changed
process-group ownership fails closed; no process-name matching or global kill.
The idle snapshot is not a hardware reservation against another operator
starting immediately afterwards; any own child failure holds this pipeline.

`status.json` reports phase and counts, not partial scores. Final evidence is
`export/pipeline-completion.json`, binding `complete-score.json`, complete3035
input manifest, composer receipt, model admission, protocol and all three staged
source packages. Raw QA/results remain private. Full production and composition
are still prerequisites at preparation time. Official submission, untouched
pretraining data, new memory and novel architecture are not claimed.
