"""A100-only stdlib controller gates; no MoviePy, media or project imports."""
import copy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import controller_a100 as control


def production(phase="sample"):
    return {"complete_population_retained": True, "anonymous": True, "policy": control.POLICY,
        "resource_policy": control.RESOURCE_POLICY, "producer_sha256": "producer", "admission_sha256": "clock",
        "runtime_id": "runtime", "status_counts": ({"qualified": 8, "pending_not_run": 3025,
            "pending_original_source_hold": 2} if phase == "sample" else {"qualified": 3033, "pending_original_source_hold": 2}),
        "population": {"counts": {"decisions": 3035, "sources": 644}}, "ordinary_source_decisions": 3033,
        "workers_requested": 16 if phase == "sample" else 32, "worker_CPU_slots_used": 8,
        "distinct_worker_CPU_slots": 8, "actual_worker_CPU_affinity_verified_before_encoding": True,
        "source_or_decision_exclusions": 0, "original_source_holds_waived": False,
        "models_or_GPUs_used": False, "official_quality_result": False, "all_official_clips_qualified": False,
        "all_ordinary_source_clips_qualified": phase == "full"}


def validate(value, phase):
    return control.validate_production(value, phase, producer_sha="producer", admission_sha="clock", runtime_id="runtime")


class ControllerContracts(unittest.TestCase):
    def test_inherited_model_environment_is_cleared(self):
        with patch.dict(os.environ, {"PYTHONPATH": "/wrong", "VIRTUAL_ENV": "/model", "CUDA_VISIBLE_DEVICES": "0"}):
            env = control.clean_env()
        self.assertNotIn("PYTHONPATH", env)
        self.assertNotIn("VIRTUAL_ENV", env)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(env["FFMPEG_BINARY"], "/usr/bin/ffmpeg")
        self.assertEqual(env["IMAGEIO_FFMPEG_EXE"], "/usr/bin/ffmpeg")
        self.assertEqual(env["OMP_NUM_THREADS"], "1")

    def test_zero_or_incomplete_contract_discovery_is_not_admission(self):
        self.assertEqual(control.validate_CPU_log("Ran 12 tests in 0.01s\n\nOK\n"), 12)
        for log in ("Ran 0 tests in 0s\nOK\n", "Ran 8 tests in 0.01s\nOK\n", "Ran 12 tests in 1s\nFAILED\n"):
            with self.assertRaisesRegex(ValueError, "actual_producer_contract"):
                control.validate_CPU_log(log)

    def test_exact_eight_sample_keeps_full_denominator_and_holds(self):
        validate(production(), "sample")
        for key, changed in (("status_counts", {"qualified": 7, "pending_not_run": 3026, "pending_original_source_hold": 2}),
                             ("status_counts", {"qualified": 8, "pending_not_run": 3027}),
                             ("original_source_holds_waived", True), ("source_or_decision_exclusions", 1)):
            value = copy.deepcopy(production())
            value[key] = changed
            with self.assertRaisesRegex(ValueError, "exact_complete_sample"):
                validate(value, "sample")

    def test_full_phase_cannot_treat_sample_as_full_production(self):
        with self.assertRaisesRegex(ValueError, "exact_complete_sample"):
            validate(production(), "full")
        validate(production("full"), "full")

    def test_sample_and_full_commands_have_explicit_different_limits(self):
        with patch.object(control, "sha", return_value="clock"):
            sample = control.producer_command("/stage", "/NAS", "/clock.json", "sample")
            full = control.producer_command("/stage", "/NAS", "/clock.json", "full")
        for command, workers, count in ((sample, "16", "8"), (full, "32", "0")):
            self.assertEqual(command[command.index("--workers") + 1], workers)
            self.assertEqual(command[command.index("--max-new-clips") + 1], count)
            self.assertEqual(command[command.index("--clip-timeout-seconds") + 1], "21600")
        with self.assertRaisesRegex(ValueError, "explicit_sample_or_full"):
            control.producer_command("/stage", "/NAS", "/clock.json", "automatic")

    def test_changed_bound_source_bytes_refuse_resume(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "source.py").write_text("original\n")
            (root / "source-manifest.json").write_text(json.dumps({"source_only": True,
                "files": {"source.py": control.sha(root / "source.py")}}))
            control.verify_sources(root)
            (root / "source.py").write_text("changed\n")
            with self.assertRaisesRegex(ValueError, "source_manifest_bytes_differ"):
                control.verify_sources(root)

    def test_foreign_process_group_is_rejected_before_signaling(self):
        with patch.object(control.os, "killpg") as kill, patch.object(control.os, "getpgrp", return_value=99):
            for pgid in (0, -1, 41, 99):
                with self.assertRaisesRegex(ValueError, "captured_owned_process_group"):
                    control.stop_owned(SimpleNamespace(pid=42), pgid)
            kill.assert_not_called()


if __name__ == "__main__":
    unittest.main()
