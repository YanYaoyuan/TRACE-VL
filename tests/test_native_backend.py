"""CPU fail-closed contracts for the explicit active Torch-only policy."""

from types import SimpleNamespace

import pytest

from trace_vl.core_vlm import native_backend as subject


def test_backend_requires_explicit_preimport_hub_disable(monkeypatch):
    monkeypatch.setenv("USE_HUB_KERNELS", "YES")
    with pytest.raises(ValueError, match="pre-import"):
        subject.prepare_backend("torch")
    monkeypatch.setenv("USE_HUB_KERNELS", "NO")
    with pytest.raises(ValueError, match="only explicit"):
        subject.prepare_backend("fp32-ieee")


def test_candidate_environment_cannot_be_mistaken_for_active_torch(monkeypatch):
    monkeypatch.setenv("USE_HUB_KERNELS", "NO")
    monkeypatch.setattr(subject.sys, "prefix", "/tmp/synthetic-candidate-env")
    with pytest.raises(ValueError, match="unchanged active"):
        subject.prepare_backend("torch")


def test_optimized_closure_is_rejected_before_provider_claim(monkeypatch, tmp_path):
    monkeypatch.setenv("USE_HUB_KERNELS", "NO")
    monkeypatch.setattr(subject.sys, "prefix", str(subject.ACTIVE_ENV))
    versions = {"torch": "2.8.0+cu128", "transformers": "5.20.2", "triton": "3.4.0", "peft": "synthetic"}
    monkeypatch.setattr(subject.importlib.metadata, "version", versions.__getitem__)
    source = tmp_path / "synthetic-hf.py"
    source.write_text("# synthetic provider contract\n")
    monkeypatch.setattr(subject, "HF_SHA", subject.sha(source))

    def wrap():
        def torch_function(*args):
            return args
        def implementation(*args):
            return args
        is_new_implementation = True

        def dispatch(*args):
            return implementation(*args) if is_new_implementation else torch_function(*args)
        return dispatch

    hf = SimpleNamespace(__file__=str(source), **{name: wrap() for name in subject.NAMES.values()})
    hub = SimpleNamespace(_kernels_enabled=False)
    monkeypatch.setattr(subject.importlib, "import_module", lambda name: hf if name == subject.HF_MODULE else hub)
    with pytest.raises(ValueError, match="optimized vendor"):
        subject.prepare_backend("torch")
