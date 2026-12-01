"""Conditional TRAIN-only capped-native adapter; never publish legacy caches.

Source proposal only. Use with the separately reviewed train.py patch in a NEW
release after the current result audit; importing this file launches nothing.
"""

import argparse
import hashlib
import inspect
from pathlib import Path

from trace_vl.core_vlm.prepare import digest
from trace_vl.core_vlm.t2_evaluate import CappedEvaluationSamples, EvaluationMedia

POLICY = "native-uniform-causal-cap128-min4-v1"
COMMON_PLAIN128 = {"run": "cedc6dd9248d381c6fc11fa8556f7f31b021f9cc3421593c2a235329738f4863",
                   "update": 128,
                   "adapter_sha256": "b33ceb5aea83e5386c8cab17adec144f865e560a3c646242be2ead222152a9df"}
VISUAL_PRODUCERS = {
    "native.py": "8e0fae18c857387f37a0dec2f56da347840e9153fe87e8d058bdce61b45bd953",
    "data.py": "59d467a3badcde8db24510b5b06e21500ebf81c0ba5954f4c4d21932f64df1bf",
    "feature_cache.py": "9fee6034b91c06deb6d1616f0416bbb661aac1549b07fa2f231369e521d14799",
    "../v3/backbone.py": "c8a569a009a8eeac922b634f645fa2d0f72d17b9a85a1cc2daedacc15e449aeb",
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def validate_arguments(args):
    if (getattr(args, "native_observation_policy", None) != POLICY
            or not getattr(args, "allow_native_observation_migration", False)
            or not getattr(args, "init_checkpoint", None)
            or not getattr(args, "feature_cache", None)
            or not getattr(args, "training_media_index", None)
            or args.steps != 64 or args.mode != "grid" or list(args.pool_grid) != [4, 4]
            or getattr(args, "recent_dense_steps", 0) != 2
            or getattr(args, "native_prefix", "all") not in ("all", "recent")
            or getattr(args, "side_attention", "none") != "none"
            or getattr(args, "temporal", "none") != "none"
            or getattr(args, "preservation_teacher", False)
            or getattr(args, "microbatch_size", 1) != 1
            or args.pixels != 65536 or args.timestamp_policy != "native-index-fps"):
        raise ValueError("capped-native policy requires authenticated plain R/F, cap64, recent2, grid4, frozen shared vision and answer CE")


def observation_binding(args, run):
    """Bind the NEW decoder independently of prefix/optimizer/question schedule."""
    validate_arguments(args)
    initial = run.get("initial_checkpoint", {})
    if any(initial.get(name) != expected for name, expected in COMMON_PLAIN128.items()):
        raise ValueError("capped pilot must use the same authenticated original Plain128 LoRA")
    package = Path(inspect.getsourcefile(CappedEvaluationSamples)).parent
    for name, expected in VISUAL_PRODUCERS.items():
        if run["code"].get(name) != expected or sha(package / name) != expected:
            raise ValueError("frozen visual producer differs")
    return {"policy": POLICY, "maximum_actual_frames": 128, "minimum_actual_frames": 4,
            "selection": "2*min(64,floor(eligible_actual_PTS/2)); exact inherited uniform indices",
            "helper_sha256": sha(__file__),
            "capped_decoder_sha256": sha(inspect.getsourcefile(CappedEvaluationSamples)),
            "training_media_index_sha256": sha(args.training_media_index),
            "frozen_visual_producers": VISUAL_PRODUCERS}


def cache_policy_root(base, binding):
    """An explicit outer namespace prevents legacy strict/capped collisions."""
    return Path(base) / POLICY / digest(binding)


class CappedNativeTrainingSamples(CappedEvaluationSamples):
    """Inherit the exact existing count/decode/audit/lock/atomic-publish path.

    The original question bounds/labels are preserved. No GDN/LM state is cached.
    CappedEvaluationSamples rejects <4 real frames; qualification must hold such
    cohorts before training rather than crop, repeat, shift or silently drop.
    """

    def __init__(self, backbone, args, rows, run):
        binding = observation_binding(args, run)
        if run.get("native_observation_binding") != binding:
            raise ValueError("run identity omits or differs from capped decoder provenance")
        child_args = argparse.Namespace(**vars(args))
        child_args.feature_cache = str(cache_policy_root(args.feature_cache, binding))
        media = EvaluationMedia(args.training_media_index, child_args.feature_cache)
        self.observation_binding = binding
        super().__init__(backbone, child_args, rows, run, media)

