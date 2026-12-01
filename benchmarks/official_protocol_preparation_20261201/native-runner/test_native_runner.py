"""CPU mock contracts only: stdlib; never import Torch/the project or decode media."""
import copy
import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

from native_runner import (
    POLICY,
    RELEASE_ID,
    NativeRunner,
    PublicRequest,
    RunnerConfig,
    authenticate_source,
    cache_binding,
    file_sha,
    free_text_record,
    load_qualified_clip,
    sampling_plan,
)

PRODUCER = "a" * 64


def fixture(root, *, frames=12, query=1., offset=10.):
    root = Path(root)
    media = root / "synthetic.mp4"
    media.write_bytes(b"mock-media-bytes-not-decoded")
    metadata = root / "metadata.json"
    metadata.write_text(json.dumps({"streams": [{"height": 64, "width": 64, "avg_frame_rate": "8/1"}],
        "frames": [{"best_effort_timestamp_time": str(3 + index / 8)} for index in range(frames)]}))
    receipt = root / "qualification.json"
    receipt.write_text(json.dumps({"schema": "qualified-native-clip-receipt-v1", "complete": True,
        "passed": True, "producer_sha256": PRODUCER, "clip_sha256": file_sha(media),
        "metadata_sha256": file_sha(metadata), "source_sha256": "b" * 64,
        "source_offset_seconds": offset, "query_source_seconds": offset + query,
        "clip_duration_seconds": max(frames / 8, query), "clip_policy": "synthetic-exclusive-window-v1",
        "end_exclusive": True, "pts_strictly_increasing": True, "decode_verified": True}))
    descriptor = root / "clip.json"
    descriptor.write_text(json.dumps({"schema": "qualified-native-clip-v1", "path": str(media),
        "clip_sha256": file_sha(media), "metadata_path": str(metadata), "metadata_sha256": file_sha(metadata),
        "qualification_path": str(receipt), "qualification_sha256": file_sha(receipt)}))
    return descriptor


def config(root, **changes):
    values = dict(runtime_source="unloaded-executed-source", model="unloaded-model", checkpoint="unloaded-final",
        common_full_checkpoint="unloaded-common", subject="conserved", feature_cache=str(Path(root) / "cache"),
        media_producer_sha256=PRODUCER)
    values.update(changes)
    return RunnerConfig(**values)


class MockRuntime:
    visual_producer = {"frozen_base": "synthetic", "source": "verified-mock"}
    proof = {"exact_checkpoint_copy": True, "this_runner_GPU_admitted": False}

    def __init__(self):
        self.calls, self.sampled, self.closed = [], [], False

    def sample(self, record, clip, metadata, plan, namespace):
        self.sampled.append((copy.deepcopy(record), str(namespace)))
        indices = list(plan["eligible_indices"][:plan["frames"]])
        pairs = [[plan["normalized_pts"][index] for index in indices[start:start + 2]]
                 for start in range(0, len(indices), 2)]
        layout = SimpleNamespace(question=record["question"], audit={"frame_indices": indices,
            "frame_times": pairs, "video_sha256": clip.clip_sha256,
            "decoded_rgb_sha256": "c" * 64, "input_ids_sha256": "d" * 64})
        return [object() for _ in range(plan["steps"])], {**record, "native_layout": layout}, {"hit": 0, "write": 0}

    def generate_native(self, steps, record, budget):
        # This is the exact boundary that the real executed factory owns. The
        # runner provides neither a live cache nor a gold/teacher-forced tensor.
        self.calls.append({"record": record, "budget": budget, "fresh_call": len(self.calls) + 1})
        return {"token_ids": [42], "response": " A\n", "eos": True, "truncated": False,
                "stop_reason": "eos", "stop_token_id": 99, "predicted_tokens": 2,
                "max_new_tokens": budget}, {"native_prefix": "all", "teacher_forcing_called": False}

    def close(self):
        self.closed = True


class RunnerContracts(unittest.TestCase):
    def test_private_annotation_objects_are_not_silently_accepted(self):
        value = {"request_id": "synthetic", "prompt": "EXACT OFFICIAL PROMPT", "qualified_clip": "clip.json", "role": "short"}
        self.assertEqual(PublicRequest.from_mapping(value).prompt, value["prompt"])
        for name in ("answer", "gold", "options", "ground_truth_time_stamp"):
            with self.assertRaises(ValueError):
                PublicRequest.from_mapping({**value, name: "PRIVATE"})

    def test_free_text_record_has_exact_prompt_and_no_extra_mc_instruction(self):
        with tempfile.TemporaryDirectory() as temporary:
            descriptor = fixture(temporary)
            clip, metadata = load_qualified_clip(descriptor, PRODUCER)
            request = PublicRequest("synthetic", "Question: exact?\nThe best option is:", str(descriptor))
            record = free_text_record(request, clip, sampling_plan(clip, metadata))
            self.assertEqual(record["question"], request.prompt)
            self.assertEqual(record["answer_text"], "unused")
            self.assertFalse({"answer", "gold", "options", "ground_truth"} & set(record))
            self.assertNotIn("Answer with the option letter only", record["question"])

    def test_exclusive_cutoff_preserves_source_clock_and_caps_actual_frames(self):
        with tempfile.TemporaryDirectory() as temporary:
            descriptor = fixture(temporary, frames=160, query=18., offset=80.)
            clip, metadata = load_qualified_clip(descriptor, PRODUCER)
            plan = sampling_plan(clip, metadata)
            self.assertEqual(plan["frames"], 128)
            self.assertEqual(plan["query_clip_seconds"], 18.)
            self.assertEqual(plan["query_source_seconds"], 98.)
            self.assertNotIn(144, plan["eligible_indices"])  # Exactly at18s is excluded.
            self.assertLess(plan["decode_end_inclusive_seconds"], 18.)

    def test_under_four_frames_holds_before_the_model_boundary(self):
        with tempfile.TemporaryDirectory() as temporary:
            descriptor = fixture(temporary, frames=3, query=.4)
            runtime = MockRuntime()
            runner = NativeRunner(config(temporary), runtime)
            with self.assertRaisesRegex(ValueError, "fewer than4"):
                runner.generate(PublicRequest("synthetic", "Exact", str(descriptor)))
            self.assertEqual(runtime.sampled, [])
            self.assertEqual(runtime.calls, [])

    def test_media_bytes_receipt_and_producer_are_authenticated(self):
        with tempfile.TemporaryDirectory() as temporary:
            descriptor = fixture(temporary)
            with self.assertRaises(ValueError):
                load_qualified_clip(descriptor, "e" * 64)
            Path(temporary, "synthetic.mp4").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "bytes changed"):
                load_qualified_clip(descriptor, PRODUCER)

    def test_bad_pts_are_not_dropped_sorted_or_repeated(self):
        with tempfile.TemporaryDirectory() as temporary:
            descriptor = fixture(temporary)
            clip, metadata = load_qualified_clip(descriptor, PRODUCER)
            metadata["frames"][1] = metadata["frames"][0]
            with self.assertRaisesRegex(ValueError, "repeated PTS"):
                sampling_plan(clip, metadata)

    def test_raw_generation_keeps_whitespace_and_invokes_only_fresh_factory_calls(self):
        with tempfile.TemporaryDirectory() as temporary:
            descriptor = fixture(temporary)
            runtime = MockRuntime()
            runner = NativeRunner(config(temporary), runtime)
            request = PublicRequest("synthetic", "EXACT PROMPT", str(descriptor))
            first, second = runner.generate(request), runner.generate(request)
            self.assertEqual(first["raw_response"], " A\n")
            self.assertEqual(second["raw_response"], first["raw_response"])
            self.assertEqual([call["fresh_call"] for call in runtime.calls], [1, 2])
            self.assertFalse({"choice", "gold_option_nll", "correct"} & set(first))
            self.assertEqual(first["observation"]["native_query_clip_seconds"], 1.)
            self.assertLess(first["observation"]["last_source_frame_time"], 11.)
            self.assertFalse(first["actual_runner_GPU_admitted"])
            self.assertFalse(first["official_ready"])
            runner.close()
            self.assertTrue(runtime.closed)

    def test_free_answer_budget_and_cache_namespace_are_declared_without_gold(self):
        with tempfile.TemporaryDirectory() as temporary:
            descriptor = fixture(temporary)
            clip, metadata = load_qualified_clip(descriptor, PRODUCER)
            plan = sampling_plan(clip, metadata)
            request = PublicRequest("synthetic", "EXACT PROMPT", str(descriptor))
            first = cache_binding(request, clip, plan, MockRuntime.visual_producer)
            changed_prompt = cache_binding(replace(request, prompt="other"), clip, plan, MockRuntime.visual_producer)
            changed_clock = cache_binding(request, replace(clip, source_offset_seconds=9.), plan, MockRuntime.visual_producer)
            self.assertNotEqual(first, changed_prompt)
            self.assertNotEqual(first, changed_clock)
            runtime = MockRuntime()
            runner = NativeRunner(config(temporary), runtime)
            result = runner.generate(replace(request, role="free"))
            self.assertEqual(result["generation_policy"]["max_new_tokens"], 64)
            self.assertIn(POLICY, Path(runtime.sampled[0][1]).parts)

    def test_existing_source_snapshot_is_required_without_importing_project(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "src/example.py"
            source.parent.mkdir()
            source.write_text("# source fixture\n")
            pins = {"release_id": RELEASE_ID, "source_files": {"src/example.py": file_sha(source)}}
            self.assertEqual(authenticate_source(root, pins)["source_files"], 1)
            source.write_text("# changed\n")
            with self.assertRaises(ValueError):
                authenticate_source(root, pins)

    def test_unadmitted_evaluation_other_architectures_and_bad_limits_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            for changes in ({"engineering_only": False}, {"subject": "new-method"},
                            {"short_max_new_tokens": 0}, {"free_max_new_tokens": 257}):
                with self.assertRaises(ValueError):
                    config(temporary, **changes).validate()
            request = PublicRequest("synthetic", "prompt", "clip", "invalid")
            with self.assertRaises(ValueError):
                PublicRequest.from_mapping(asdict(request))


if __name__ == "__main__":
    unittest.main()
