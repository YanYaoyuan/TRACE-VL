"""CPU contracts for admission and complete-population gating; no model imports."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from contract import ARMS, complete_populations, digest, sha, validate_binding, write
from finalize import paired


class Contracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def cohort(self, *, independent=True, minimum=256):
        manifest, media = self.root / "manifest.jsonl", self.root / "media.json"
        manifest.write_text("fixture\n")
        media.write_text("{}\n")
        receipt = self.root / "qualification.json"
        write(receipt, {"complete": True, "passed": True, "no_selected_row_dropped": True,
            "minimum_actual_frames": minimum, "prior_training_source_overlap": 0,
            "prior_development_source_overlap": 0})
        binding = self.root / "binding.json"
        write(binding, {"purpose": "independent-development", "split": "val", "questions": 600,
            "source_clusters": 300, "manifest_sha256": sha(manifest), "media_index_sha256": sha(media),
            "qualification_receipt_path": str(receipt), "qualification_receipt_sha256": sha(receipt),
            "independent_from_prior_training_and_development": independent})
        return binding, manifest, media

    def test_independent_cohort_is_admitted(self):
        binding, manifest, media = self.cohort()
        self.assertEqual(validate_binding(binding, manifest, media)["source_clusters"], 300)

    def test_old_development_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "new_300_source"):
            validate_binding(*self.cohort(independent=False))

    def test_cap_collapse_is_not_admitted(self):
        with self.assertRaisesRegex(ValueError, "qualification"):
            validate_binding(*self.cohort(minimum=128))

    def test_changed_source_receipt_is_rejected(self):
        binding, manifest, media = self.cohort()
        (self.root / "qualification.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "receipt_changed"):
            validate_binding(binding, manifest, media)

    def test_partial_four_arm_population_blocks_quality(self):
        binding, _manifest, _media = self.cohort()
        value = json.loads(binding.read_text())
        value["questions"] = 1
        write(binding, value)
        for arm in ARMS:
            folder = self.root / "eval" / arm
            run = {"ids": ["unit"], "arm": arm, "package_sha256": "package",
                "data_binding_sha256": sha(binding)}
            run["id"] = digest(run)
            write(folder / "run.json", run)
            (folder / "questions").mkdir()
            if arm != ARMS[-1]:
                (folder / "questions" / (hashlib.sha256(b"unit").hexdigest() + ".json")).write_text("{}")
        with self.assertRaisesRegex(ValueError, "all_four_complete"):
            complete_populations(self.root, binding, "package")

    def test_source_cluster_contrast_retains_pairing(self):
        left = [{"id": str(i), "source": str(i // 2), "nll": 2., "correct": 1} for i in range(6)]
        right = [{**row, "nll": 3., "correct": 0} for row in left]
        result = paired(left, right)
        self.assertEqual(result["source_clusters"], 3)
        self.assertEqual(result["nll"]["ci95"], [-1., -1.])
        self.assertEqual(result["accuracy_pp"]["ci95"], [100., 100.])


if __name__ == "__main__":
    unittest.main()
