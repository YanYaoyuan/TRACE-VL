"""A100 CPU-only tests. Authored here; not executed on the authoring PC."""
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("source_census", Path(__file__).with_name("qualify_sources.py"))
q = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(q)


def media(ticks=(100, 101, 102, 103, 104), duration_ticks=5, base="1/10"):
    return {"streams": [{"width": 640, "height": 480, "time_base": base,
                          "duration_ts": duration_ticks}],
            "frames": [{"best_effort_timestamp": tick} for tick in ticks],
            "format": {"duration": str(Fraction(duration_ticks) * Fraction(base))}}


class SourceQualificationTests(unittest.TestCase):
    def test_exact_tick_origin_and_duration(self):
        parsed = q.parse_probe(media())
        self.assertEqual(parsed["pts_origin"], "10")
        self.assertEqual(parsed["normalized_pts"], ["0", "1/10", "1/5", "3/10", "2/5"])
        self.assertEqual(parsed["duration"], "1/2")

    def test_duplicate_pts_are_held(self):
        with self.assertRaisesRegex(q.Hold, "nonincreasing"):
            q.parse_probe(media((1, 2, 2)))

    def test_reversed_pts_are_held(self):
        with self.assertRaisesRegex(q.Hold, "nonincreasing"):
            q.parse_probe(media((3, 2, 1)))

    def test_missing_integer_pts_are_held(self):
        value = media()
        value["frames"][0] = {"best_effort_timestamp_time": "10.0"}
        with self.assertRaisesRegex(q.Hold, "integer_frame_pts"):
            q.parse_probe(value)

    def test_duration_must_bound_last_frame(self):
        with self.assertRaisesRegex(q.Hold, "duration_does_not_bound"):
            q.parse_probe(media(duration_ticks=4))

    def test_empty_frames_are_held(self):
        with self.assertRaisesRegex(q.Hold, "missing_video"):
            q.parse_probe(media(()))

    def test_ceil_then_clamp_to_video(self):
        parsed = q.parse_probe(media())
        row = q.prefix_record("0.11", parsed)
        self.assertEqual(row["requested_ceil_seconds"], 1)
        self.assertEqual(row["source_video_clamped_end"], "1/2")
        self.assertEqual(row["estimated_source_eligible_frames"], 5)
        self.assertEqual(row["native_sample_frames_if_pts_preserved"], 4)
        self.assertTrue(row["duration_clamped"])
        self.assertFalse(row["clip_qualified"])

    def test_end_is_exclusive(self):
        parsed = q.parse_probe(media((0, 1, 2, 3, 4, 5), duration_ticks=6, base="1/2"))
        row = q.prefix_record("1", parsed)
        self.assertEqual(row["estimated_source_eligible_frames"], 2)
        self.assertEqual(row["strict_annotation_pts_le_count"], 3)
        self.assertEqual(row["source_prefix_status"], "held_under4")

    def test_zero_prefix_retained(self):
        row = q.prefix_record(0, q.parse_probe(media()))
        self.assertTrue(row["empty_prefix"])
        self.assertEqual(row["source_prefix_status"], "held_under4")

    def test_minimum_exactly_four_and_cap128(self):
        parsed = q.parse_probe(media(tuple(range(400)), duration_ticks=400, base="1/100"))
        self.assertEqual(q.prefix_record(4, parsed)["native_sample_frames_if_pts_preserved"], 128)
        short = q.parse_probe(media((0, 1, 2, 3), duration_ticks=4))
        self.assertEqual(q.prefix_record(1, short)["source_prefix_status"], "feasible")

    def test_atomic_new_never_replaces(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "evidence.json"
            q.write_new(target, {"a": 1})
            with self.assertRaises(FileExistsError):
                q.write_new(target, {"a": 2})
            self.assertEqual(json.loads(target.read_bytes()), {"a": 1})

    def test_sealed_unit_rejects_tampering_and_binding_change(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            binding = {"metadata": "pin", "source_sha256": "abc", "tool_sha256": "def"}
            q.write_new(folder / "binding.private.json", binding)
            q.write_new(folder / "result.private.json", {"status": "passed"})
            q.seal(folder)
            self.assertEqual(q.verify_unit(folder, binding), {"status": "passed"})
            with self.assertRaisesRegex(q.Hold, "binding_differs"):
                q.verify_unit(folder, {**binding, "source_sha256": "changed"})
            (folder / "result.private.json").write_text('{"status":"held"}')
            with self.assertRaisesRegex(q.Hold, "integrity_failed"):
                q.verify_unit(folder, binding)

    def test_population_and_resources_keep_held_decisions(self):
        decisions = [SimpleNamespace(decision_id=str(i), parent_index=i, poll_index=None,
                                     video="private-source", annotation_time=t, requested_clip_end=1 if t else 0)
                     for i, t in enumerate((0, 0.1, 0.4))]
        measured = q.parse_probe(media())
        results = [{"source": "private-source", "status": "passed", "measured": measured,
                    "source_stat": {"bytes": 100}, "binding_sha256": "binding"}]
        rows, aggregate = q.decisions_and_aggregate(SimpleNamespace(decisions=decisions), results)
        self.assertEqual(len(rows), 3)
        self.assertEqual(aggregate["decision_status_counts"]["held_under4"], 1)
        self.assertEqual(Fraction(aggregate["estimated_total_prefix_seconds"]), 1)
        self.assertEqual(Fraction(aggregate["source_rate_prorated_storage_bytes_estimate"]), 200)
        self.assertNotIn("private-source", json.dumps(aggregate))

    def test_no_source_omission_or_duplicate(self):
        population = SimpleNamespace(decisions=[SimpleNamespace(video="a")])
        with self.assertRaisesRegex(q.Hold, "population_not_exact"):
            q.decisions_and_aggregate(population, [])
        with self.assertRaisesRegex(q.Hold, "population_not_exact"):
            q.decisions_and_aggregate(population, [{"source": "a"}, {"source": "a"}])

    def test_byte_hash_detects_mutation(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture"
            path.write_bytes(b"old")
            with patch.object(q, "stat_key", side_effect=[{"bytes": 3}, {"bytes": 4}]):
                with self.assertRaisesRegex(q.Hold, "changed_during_hash"):
                    q.sha(path)

    def test_pinned_populations_are_exact_and_not_readme_3100(self):
        self.assertEqual(q.EXPECTED["sources"], 644)
        self.assertEqual(q.EXPECTED["decisions"], 3035)
        self.assertEqual(q.EXPECTED["mc_decisions"] + q.EXPECTED["far_decisions"], 3035)
        self.assertEqual(q.POLICY["minimum_actual_frames"], 4)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "A100 CPU ffmpeg tools required")
    def test_real_synthetic_media_full_decode_and_resume(self):
        """Exercise actual tools on an eight-frame synthetic video, CPU only."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources, private = root / "sources", root / "private"
            sources.mkdir()
            private.mkdir()
            process = subprocess.run([shutil.which("ffmpeg"), "-v", "error", "-nostdin", "-threads", "1",
                                      "-f", "lavfi", "-i", "color=black:s=16x16:r=4:d=2",
                                      "-an", "-c:v", "mpeg4", "-threads", "1", "-n", str(sources / "fixture.mp4")],
                                     capture_output=True, timeout=60, check=False)
            self.assertEqual(process.returncode, 0, process.stderr.decode(errors="replace"))
            tools = {name: q.tool_identity(name) for name in ("ffprobe", "ffmpeg")}
            common = {"synthetic_test_only": True, "tools_sha256": q.digest(tools)}
            result = q.qualify_one("fixture.mp4", sources, private, common, tools, 60, time.monotonic() + 60)
            self.assertEqual(result["status"], "passed", result)
            self.assertEqual(result["full_decode_frame_count"], 8)
            with patch.object(q, "command_run", side_effect=AssertionError("valid resumed unit must not decode again")):
                resumed = q.qualify_one("fixture.mp4", sources, private, common, tools, 60, time.monotonic() + 60)
            self.assertEqual(resumed, result)


if __name__ == "__main__":
    unittest.main()
