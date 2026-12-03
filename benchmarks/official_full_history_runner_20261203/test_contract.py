"""A100 stdlib CPU contracts; no project/model imports or benchmark media."""
import tempfile
import unittest
from pathlib import Path

from common import digest, sha, validate_generation, write_new
from descriptor import load_descriptor
from run_benchmark import input_descriptors
from runtime import public_request


class Contracts(unittest.TestCase):
    def test_public_request_rejects_gold_or_extra_annotation_fields(self):
        request = {"request_id": "synthetic", "prompt": "Question", "qualified_clip": "unopened", "role": "short"}
        self.assertEqual(public_request(request), request)
        with self.assertRaisesRegex(ValueError, "exact_public_prompt_clip_request_required"):
            public_request({**request, "gold": "A"})

    def test_raw_generation_EOS_and_truncation_boundaries(self):
        value = {"token_ids": [], "response": "", "eos": True, "truncated": False,
                 "stop_reason": "eos", "stop_token_id": 3, "predicted_tokens": 1, "max_new_tokens": 8}
        validate_generation(value, 8)
        with self.assertRaisesRegex(ValueError, "raw_full_vocabulary_generation_contract_differs"):
            validate_generation({**value, "max_new_tokens": 64}, 8)

    def test_unbound_encoded_clock_descriptor_rejected_before_media(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "descriptor.json"
            write_new(path, {"schema": "official-ovo-moviepy-encoded-clip-v1", "purpose": "benchmark",
                             "decision_id": "synthetic", "id": "unbound"})
            with self.assertRaisesRegex(ValueError, "encoded_descriptor_identity_differs"):
                load_descriptor(path, {})

    def test_partial_input_population_cannot_start_benchmark(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "inputs.json"
            value = {"schema": "official-ovo-encoded-input-manifest-v1", "complete": True,
                     "annotation_sha256": "synthetic", "descriptors": []}
            value["id"] = digest(value)
            write_new(path, value)
            with self.assertRaisesRegex(ValueError, "complete3035_encoded_inputs_required"):
                input_descriptors(path, sha(path), [], {"annotation_sha256": "synthetic"})


if __name__ == "__main__":
    unittest.main()
