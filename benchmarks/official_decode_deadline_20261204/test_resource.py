"""A100-only stdlib contracts; no model, project or media imports/execution."""
import ast
import hashlib
import unittest

import deadline_adapter as d


class ResourceContracts(unittest.TestCase):
    def test_actual_frozen_sample_changes_only_two_timeout_keywords(self):
        original = d.frozen_sample_ast()
        before = ast.dump(original, include_attributes=False)
        changed, original_sha = d.derive_sample(original)
        self.assertEqual(ast.dump(original, include_attributes=False), before)
        self.assertEqual(original_sha, hashlib.sha256(before.encode()).hexdigest())
        calls = d.decode_calls(changed)
        self.assertEqual(len(calls), 2)
        self.assertEqual([[(key.arg, key.value.value) for key in call.keywords if key.arg == "timeout"]
                          for call in calls], [[("timeout", 1800)], [("timeout", 1800)]])

    def test_unexpected_or_already_wrapped_decode_calls_are_rejected(self):
        method = ast.parse("def sample(self):\n    data.decode_observation(row, timeout=180)\n    data.decode_observation(row)\n").body[0]
        with self.assertRaisesRegex(ValueError, "exact_two_original_default_timeout_calls"):
            d.derive_sample(method)
        method = ast.parse("def sample(self):\n    data.decode_observation(row)\n").body[0]
        with self.assertRaisesRegex(ValueError, "exact_two_original_default_timeout_calls"):
            d.derive_sample(method)

    def test_executable_wrapper_preserves_arguments_and_rejects_other_scripts(self):
        args = ["--protocol", "unchanged.json", "--shard", "2"]
        script, actual = d.wrapper_arguments(["-B", str(d.RUNTIME / "run_benchmark.py"), *args])
        self.assertEqual(script, d.RUNTIME / "run_benchmark.py")
        self.assertEqual(actual, args)
        for bad in ([str(d.RUNTIME / "run_benchmark.py")], ["-B", "/tmp/unbound.py"],
                    ["-B", str(d.RUNTIME / "score_complete.py")]):
            with self.assertRaises(ValueError):
                d.wrapper_arguments(bad)

    def test_admission_requires_all_three_subjects_and39_fresh_caches(self):
        subjects = {name: {"passed": True, "fresh_cache_events": 13, "A_B_A_isolation_exact": True,
                           "cases": [{"passed": True} for _ in range(4)]} for name in d.SUBJECTS}
        value = {"complete": True, "passed": True, "engineering_only": True,
                 "package_sha256": d.RUNTIME_MANIFEST, "benchmark_questions_read": 0,
                 "quality_scored": False, "subjects": subjects}
        d.validate_resource_admission(value)
        subjects["full_full"]["fresh_cache_events"] = 12
        with self.assertRaisesRegex(ValueError, "fresh_three_subject39"):
            d.validate_resource_admission(value)
        subjects["full_full"]["fresh_cache_events"] = 13
        del subjects["original4b_full"]
        with self.assertRaisesRegex(ValueError, "fresh_three_subject39"):
            d.validate_resource_admission(value)


if __name__ == "__main__":
    unittest.main()
