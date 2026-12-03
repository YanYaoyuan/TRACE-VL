"""A100-only stdlib contracts; no project/model/media imports or execution."""
from pathlib import Path
import signal
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import pipeline as p


def receipts():
    counts = {"qualified": 3033, "pending_original_source_hold": 2}
    control = {"complete": True, "passed": True, "phase": "full", "binding_sha256": "binding",
        "control_manifest_sha256": p.CPU_CONTROL_MANIFEST_SHA, "producer_manifest_sha256": p.PRODUCER_MANIFEST_SHA,
        "status_counts": counts, "workers_requested": 32, "models_or_GPUs_used": False,
        "clock_receipt_sha256": "clock"}
    production = {"complete_population_retained": True, "all_ordinary_source_clips_qualified": True,
        "all_official_clips_qualified": False, "status_counts": counts, "ordinary_source_decisions": 3033,
        "population": {"counts": {"decisions": 3035, "sources": 644}}, "producer_sha256": p.PRODUCER_SHA,
        "workers_requested": 32, "admission_sha256": "clock", "worker_CPU_slots_used": 32,
        "distinct_worker_CPU_slots": 32, "actual_worker_CPU_affinity_verified_before_encoding": True,
        "source_or_decision_exclusions": 0, "original_source_holds_waived": False,
        "models_or_GPUs_used": False, "official_quality_result": False}
    return control, production


class PipelineContracts(unittest.TestCase):
    def test_busy_or_low_memory_GPUs_cannot_be_taken_over(self):
        devices = "\n".join(f"{index}, 40000, NVIDIA A100" for index in range(4))
        self.assertTrue(p.gpu_snapshot(devices, "")["all_four_idle"])
        self.assertFalse(p.gpu_snapshot(devices, "12345\n67890\n")["all_four_idle"])
        low = devices.replace("0, 40000", "0, 30000")
        self.assertFalse(p.gpu_snapshot(low, "")["all_four_idle"])
        self.assertEqual(p.gpu_snapshot(devices, "12345")["unowned_processes_stopped"], 0)

    def test_complete_ordinary_receipt_keeps_original_two_holds(self):
        control, production = receipts()
        p.validate_full_CPU_receipt(control, production, binding_sha="binding")
        for changed in ({**production, "status_counts": {"qualified": 3035}},
                        {**production, "original_source_holds_waived": True},
                        {**production, "source_or_decision_exclusions": 1}):
            with self.assertRaises(ValueError):
                p.validate_full_CPU_receipt(control, changed, binding_sha="binding")
        with self.assertRaises(ValueError):
            p.validate_full_CPU_receipt(control, production, binding_sha="foreign-binding")

    def test_partial_composition_cannot_unlock_GPU_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "inputs.private.json"
            value = {"schema": "official-ovo-encoded-input-manifest-v1", "complete": True,
                     "annotation_sha256": p.ANNOTATION_SHA, "descriptors": []}
            value["id"] = p.digest(value)
            p.write(path, value)
            receipt = {"complete": True, "passed": True, "ordinary_decisions": 3033, "held_decisions": 2,
                "all_original_decisions_retained": 3035, "input_manifest_sha256": p.sha(path),
                "runtime_manifest_sha256": "runtime", "protocol_sha256": p.CONFIG_SHA}
            with self.assertRaisesRegex(ValueError, "sealed_complete3035"):
                p.validate_manifest(path, receipt, runtime_sha="runtime")

    def test_last_subject_must_finish_before_any_scorer_can_run(self):
        ids = ["decision-" + str(index) for index in range(3035)]
        names = [SimpleNamespace(name=p.hashlib.sha256(key.encode()).hexdigest() + ".json") for key in ids]
        def read_run(path):
            subject = Path(path).parent.name
            value = {"subject": subject, "ids": ids, "package_sha256": "runtime", "protocol_sha256": p.CONFIG_SHA,
                     "admission_sha256": p.MODEL_ADMISSION_SHA, "input_manifest_sha256": "inputs"}
            value["id"] = p.digest(value)
            return value
        def files(path, _pattern):
            return names if path.parent.name != "original4b_full" else names[:-1]
        with patch("pipeline.read", side_effect=read_run), patch.object(Path, "glob", files):
            with self.assertRaisesRegex(ValueError, "all_three_complete3035"):
                p.complete_populations(Path("unopened"), ids, manifest_sha="inputs", runtime_sha="runtime")

    def test_cleanup_escalates_exited_owned_leader_but_rejects_foreign_group(self):
        child = SimpleNamespace(pid=731, returncode=0, wait=Mock(return_value=0))
        with patch("pipeline.os.getpgrp", return_value=999), \
                patch("pipeline.os.getpgid", side_effect=ProcessLookupError), patch("pipeline.os.killpg") as kill:
            p.stop_owned(child, 731)
            self.assertEqual(kill.call_args_list, [call(731, signal.SIGTERM), call(731, signal.SIGKILL)])
            with self.assertRaisesRegex(ValueError, "captured_owned_group"):
                p.stop_owned(child, 999)

    def test_partial_or_foreign_shard0_marker_cannot_release_other_shards(self):
        ids = ["decision-" + str(index) for index in range(3035)]
        partial = p.json.JSONDecodeError("unfinished writer", "{", 1)
        with patch("pipeline.read", side_effect=partial):
            self.assertFalse(p.published_subject_ready("unopened", "full_full", ids,
                                                      manifest_sha="inputs", runtime_sha="runtime"))
        foreign = {"subject": "grid_full", "ids": ids}
        foreign["id"] = p.digest(foreign)
        with patch("pipeline.read", return_value=foreign):
            with self.assertRaisesRegex(ValueError, "complete_bound_subject_run_identity"):
                p.published_subject_ready("unopened", "full_full", ids,
                                          manifest_sha="inputs", runtime_sha="runtime")


if __name__ == "__main__":
    unittest.main()
