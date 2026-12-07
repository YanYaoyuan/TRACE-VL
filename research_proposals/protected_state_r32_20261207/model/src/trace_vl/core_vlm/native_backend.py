"""Fail-closed TORCH-only provider identity for the new calibration release.

Call on every rank before Backbone construction, with USE_HUB_KERNELS=NO set
before Python imports. A future precision bridge needs its own admitted release
and bootstrap; this module never silently installs or adopts another backend.
"""

import hashlib
import importlib
import importlib.metadata
import inspect
import os
import sys
from pathlib import Path

HF_MODULE = "transformers.models.qwen3_5.modeling_qwen3_5"
HF_SHA = "b4b17fe08d8d54da34a0fce78639666279ae7fd0a9e4ec06fce6602774707ca3"
ACTIVE_ENV = Path("/data/yyy/TRACE-VL/.venv")
NAMES = {"chunk": "torch_chunk_gated_delta_rule", "recurrent": "torch_recurrent_gated_delta_rule",
         "conv": "causal_conv1d_fn", "conv_update": "causal_conv1d_update"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_backend(policy="torch"):
    """Authenticate actual captured implementations; no package/model writes."""
    if policy != "torch" or os.environ.get("USE_HUB_KERNELS") != "NO":
        raise ValueError("only explicit pre-import USE_HUB_KERNELS=NO TORCH policy is admitted")
    if Path(sys.prefix).resolve() != ACTIVE_ENV:
        raise ValueError("this release uses only the unchanged active Torch environment")
    versions = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "triton", "peft")}
    if versions["torch"] != "2.8.0+cu128" or versions["transformers"] != "5.20.2" or versions["triton"] != "3.4.0":
        raise ValueError("native backend dependency identity changed")
    hub = importlib.import_module("transformers.integrations.hub_kernels")
    if hub._kernels_enabled:
        raise ValueError("Hub kernels were enabled before provider admission")
    hf = importlib.import_module(HF_MODULE)
    if sha(hf.__file__) != HF_SHA:
        raise ValueError("native HF reference source changed")
    providers = {}
    for key, name in NAMES.items():
        current, seen, closure = getattr(hf, name), set(), None
        while callable(current) and id(current) not in seen:
            seen.add(id(current))
            values = inspect.getclosurevars(current).nonlocals if inspect.isfunction(current) else {}
            if "implementation" in values and "torch_function" in values:
                closure = values
                break
            current = getattr(current, "__wrapped__", None)
        if (closure is None or closure.get("is_new_implementation") is not False
                or closure["implementation"] is not closure["torch_function"]):
            raise ValueError("native TORCH provider is absent or an optimized vendor was selected")
        selected = closure["implementation"]
        if selected.__module__ != HF_MODULE or sha(inspect.getsourcefile(selected)) != HF_SHA:
            raise ValueError("selected operator is not the authenticated HF Torch reference")
        providers[key] = {"provider": "HF Torch reference", "module": selected.__module__,
                          "qualname": selected.__qualname__, "source_sha256": HF_SHA,
                          "optimized_vendor": False}
    return {"policy": "hf-torch-reference-v1", "requested": policy, "before_backbone": True,
            "versions": versions, "hf_source_sha256": HF_SHA, "helper_sha256": sha(__file__),
            "providers": providers, "hub_kernels": False, "USE_HUB_KERNELS": "NO",
            "package_or_operator_mutation": False, "auto_adopted_backend": False}
