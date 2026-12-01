# Actual TRAIN single-GPU engineering gate v3 — source only

`probe.py` is a finite engineering admission helper, not another trainer or a benchmark evaluator. It reuses the authenticated release's actual model factory, answer loss, frozen-media decoder/cache, optimizer factory, zero-initial native parity validator, parameter audit and checkpoint save/restore functions. No tests, imports, model code, media or remote operations were executed on the authoring PC.

Before project imports, stdlib gates authenticate this engineering source manifest, the supplied new full source release, actual completed continued-F parent run/parameter/file pins, the fixed 4,096-row TRAIN manifest/media-index hashes and base model file hashes. The exact new release ID and engineering manifest SHA are required CLI arguments. All four devices must be A100s with at least 30 GiB free and no compute applications. This helper then owns **only physical GPU0**, visible as `cuda:0`, with the unchanged Torch backend/environment and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. No other GPU is used or stopped.

Technical selection chooses the first ID-sorted TRAIN row among the fixed first 64 with 64 actual capped blocks. It consults only source/PTS qualification and count, never answer/question quality. There is no fallback to a shorter or different evaluation example. The selected source's bytes are checked against the qualified index. The source path, full TRAIN row, decoded frame audit, question/answer and all raw errors remain private on A100.

The real 128-frame frozen visual observation is built by the unchanged capped decoder under a new engineering cache namespace, bound to the new native source producer and audited parent. No old cache entry is imported or relabeled. F/T/S sequentially share that observation and reset to exact parent LM LoRA; T/S receive exactly matching random down/zero-up initialization. The release's validator requires exact initial prefix embeddings, M-RoPE, teacher-forced full-vocabulary logits/EOS targets, first cached full-vocabulary logits and raw greedy generation against F. No generated text is exported.

Each arm gets **two genuine TRAIN QA optimizer updates** on that one question. This is explicitly two repeated engineering presentations, not the 4,096-example curriculum. LoRA gradients/movement must be finite and positive; T/S must move `up` on update one and `down` by update two. The helper writes honest `checkpoint-000002` artifacts under engineering-only run IDs. It deliberately corrupts parameters, optimizer tensor state/LR and RNG, restores through the real checkpoint helpers, and requires exact complete state plus teacher/full-vocabulary/EOS roundtrip. Full-pilot guards remain **256 updates / four ranks / 4,096 presentations**, unchanged. The normal full-pilot evaluator rejects these engineering checkpoints independently.

## Root-reviewed A100 execution

First run the helper's CPU contracts and the full new release's A100 CPU contracts. Then stage the frozen engineering directory and invoke the real helper in the original active environment. Fill both reviewed hashes from the staged manifests. Use a new engineering output root and private log; do not redirect logs into the export directory.

```bash
python -m unittest discover -s ENGINEERING_SOURCE_DIRECTORY -p 'test_*.py'

CUDA_VISIBLE_DEVICES=0 USE_HUB_KERNELS=NO CUBLAS_WORKSPACE_CONFIG=:4096:8 \
python ENGINEERING_SOURCE_DIRECTORY/probe.py \
  --source-root NEW_AUTHENTICATED_RELEASE_SOURCE_ROOT \
  --expected-release-id NEW_ORDERED_RELEASE_ID \
  --engineering-manifest-sha256 ENGINEERING_SOURCE_MANIFEST_SHA256 \
  --parent /data/yyy/tracevl-runs/native-calibration-20261201-001/train/none/checkpoint-000256 \
  --model /data/yyy/tracevl-data/core-pool-probe-2efc7cc/model \
  --manifest EXISTING_BALANCED4096_TRAIN_MANIFEST \
  --media-index EXISTING_BALANCED4096_QUALIFIED_MEDIA_INDEX \
  --private-root NEW_ENGINEERING_ROOT/private \
  --receipt NEW_ENGINEERING_ROOT/export/single-gpu-receipt.json \
  --wall-seconds 900
```

Set `umask 077` in the launch shell. Export only the aggregate receipt: hashes, timing, parameter-gradient/movement and parity/roundtrip proof. Detailed source/row identities, prompts, targets, outputs, PTS, tensors/checkpoints and error logs stay on A100. `full_pilot_eligible` remains false. A timeout/failure is a failed engineering attempt; preserve the private log and use a new output root after any source correction. No benchmark quality, official scores, training gain or completion of the full pilot is claimed.

The optional next engineering stage is a genuine four-rank two-update stop of the existing authenticated full trainer (`--updates 256 --stop-after 2`) in separate engineering directories, with truthful update-two checkpoints and `completed=false` status. This single-GPU helper does not weaken the trainer to world1/two updates and does not implement another DDP loop.

## Version-two runtime correction

Version one is preserved. Version two removes two unused imports in the focused test source and stops forcing global deterministic algorithms. [PyTorch 2.8 documents](https://docs.pytorch.org/docs/2.8/generated/torch.use_deterministic_algorithms.html) that CUDA floating-point/complex `cumsum` raises when that flag is true; the admitted Torch GDN path uses that operation. The probe keeps manual seeds, CUBLAS configuration and existing backend flags, records the actual runtime flags, and preserves every exact prefix/full-vocabulary/raw-generation/checkpoint parity assertion. It resets peak CUDA memory statistics before each arm, so the recorded per-arm peak is no longer cumulative across F/T/S. This does not change the frozen core source release or establish a quality result.

## Version-three optimizer-state hashing correction

Version two reached F’s two actual QA updates, then its engineering state-signature helper encountered a scalar AdamW `step` tensor. The frozen core tensor digester reinterprets bytes with `view(torch.uint8)`, which rejects zero-dimensional inputs. Version three passes a flattened tensor to that existing digester and separately binds the original shape and dtype. Scalar `[]` and one-element `[1]` states therefore remain distinct. A new A100 Torch CPU regression builds actual AdamW scalar/vector state and uses the real core digester, covering value, dtype, original shape, vector order and mapping-order behavior. Prior versions and frozen core release remain unchanged; all parity, exact restore, runtime and privacy checks are preserved.
