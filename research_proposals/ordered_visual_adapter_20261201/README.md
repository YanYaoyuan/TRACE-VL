# Ordered visual value adapter — isolated source draft

This folder proposes one paired training experiment. No method is established, and no tests, imports, model code, or remote operations were run on the authoring PC. No existing core source is changed here.

`ordered_visual_adapter.py` fits the existing `dense_input=True` hook: `[K,H,W,D]`, spatial grid, `(4,4)`, and the supplied pooled baseline become `[K,16,D]`. The new residual is formed in FP32 before pooling, then averaged with the exact nonoverlapping integer bins from `qa.grid_pool`; it is added to the supplied baseline. The first historical block and last two blocks are unchanged. Native prefix emits only historical adapter outputs; recent blocks remain the original dense tokens. T uses the ordered difference and S the symmetric sum of the same two completed blocks. Both have the same rank32 parameters, shapes and operations, and exact-zero output initialization. Only frozen dense features can be cached; trained adapter outputs must be recomputed. No vision-tower backprop is introduced.

## Required source integration, not performed here

In a **new authenticated source release**, update the existing `NativeVideoQALoss.prefix` guard only as follows:

```python
if (hasattr(self, "temporal") and history_steps < 1
        and not getattr(self.temporal, "allow_empty_history", False)):
    raise ValueError("a trainable temporal module requires pooled historical blocks")
```

All existing adapters retain their previous behavior. This candidate opts in with `allow_empty_history=True`; K=2 and K=3 have `max(K-3,0)=0` eligible historical predecessor pairs and return their supplied baseline plus a connected exact zero. **K=2 emits no temporal output at all**, so the guard change alone is insufficient: the new native prefix must also connect `temporal.zero_link()` to the returned prefix embeddings for both short cases, without changing their values or positions. `zero_link()` covers both full Parameters through autograd indexing; their finite zero gradients are valid when the global active-pair count is zero. Require positive module gradients only for a global batch with active historical pairs. Do not remove/re-add registered modules or monkeypatch prefix methods. Authenticate the changed native file, trainer, and producer in a new release/cache policy; existing frozen native hashes cannot be silently reused.

`factory.make_candidate` calls the existing native `make_native_qa`, attaches the candidate under `temporal.` (the existing parameter-group namespace), and returns an explicit architecture descriptor with native/module/factory/pilot SHA256 hashes. It refuses a mismatched native source SHA or a release without the empty-history guard; the substring check is only a preliminary compatibility check and **does not prove the required short-prefix zero anchor exists**. The future trainer must record the returned descriptor in run and checkpoint identity; inherited baseline `architecture_config()` alone is insufficient. `checkpoint_candidate` / `load_candidate` describe adapter-only state and require FP32 on both sides plus exact copying. A real checkpoint must also bind LM LoRA, optimizer/group multipliers, RNG, data order, input/cache/source hashes and final update. F has no adapter and is cheaper; only T/S are parameter/FLOP matched. This draft is not training-ready until that integration/source migration is implemented and admitted.

`pilot.json` fixes contemporaneous F/T/S from the same **completed continued-F** LoRA, fresh optimizers, 4,096 common presentations and 256 updates on four cards. Both T−F and T−S are primary NLL comparisons; a T−S win while both lose to F cannot pass. The practical accuracy threshold is T−F. These are draft preregistration choices, to be frozen with authenticated runtime bindings before quality execution. No launch script is included.

## A100 CPU contract command

Run only on A100 after staging the draft folder into a Python environment with torch and the relevant core source on `PYTHONPATH`:

```bash
python -m unittest discover -s DOC/experiment-reviews/ordered-visual-adapter-20261201 -p 'test_*.py'
```

Tests cover zero parity, FP32 storage under autocast, real finite two-step gradients, exact irregular-bin residual pooling, pair-order behavior, prefix isolation, short-prefix connected zeros, malformed/nonfinite layouts, immutable input tensors, and strict checkpoint metadata/tensor validation. These are CPU tensor contracts; they do not substitute for actual native-QA gradient, DDP, generation/cache, save/resume, parameter/FLOP and four-card engineering admission. Native timestamp/token/position parity and the K2 opt-in must be checked in that authenticated integration release before training.
