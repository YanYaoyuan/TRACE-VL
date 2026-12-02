"""Focused CPU contracts. Run on A100, never on the authoring PC."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import zipfile

import prepare_cohort as subject
from run_discovery import discover


def simple_alias(value):
    return {Path(str(value)).stem}


class CohortContracts(unittest.TestCase):
    def test_documented_scope_rejects_project_wide_or_legacy_broad_independence(self):
        value = subject.development_scope()
        subject.validate_development_scope(value)
        self.assertEqual(value["purpose"], "documented-lineage-disjoint-development")
        self.assertNotIn("independent_from_prior_training_and_development", value)
        self.assertTrue(value["project_unknown_legacy_archive_audit_pending"])
        for unsupported in ({**value, "project_wide_exposure_audit_complete": True},
                            {**value, "independent_from_prior_training_and_development": True},
                            {**value, "purpose": "independent-development"}):
            with self.assertRaisesRegex(ValueError, "independence_claim_not_supported"):
                subject.validate_development_scope(unsupported)

    def test_GNU_find_preserves_recursive_manifest_coverage_without_following_directory_links(self):
        with tempfile.TemporaryDirectory() as name:
            top = Path(name)
            root = top / "runs"
            for folder in (root, root / ".hidden/deep/cache", root / "train/F", root / "file-link"):
                folder.mkdir(parents=True, exist_ok=True)
            for folder in (root, root / ".hidden/deep/cache", root / "train/F"):
                (folder / "run.json").write_text("{}")
            (root / "train/F/run.json.bak").write_text("ignored")
            outside = top / "outside"
            outside.mkdir()
            (outside / "run.json").write_text("{}")
            (root / "file-link/run.json").symlink_to(outside / "run.json")
            (root / "directory-link").symlink_to(outside, target_is_directory=True)
            (root / "broken-file-link").mkdir()
            (root / "broken-file-link/run.json").symlink_to(top / "missing-manifest.json")
            # The prior glob has no file-type filter; discovery must not add one.
            (root / "directory-named/run.json").mkdir(parents=True)
            expected = {p.relative_to(root) for p in root.rglob("run.json")}
            found = {p.relative_to(root) for p in discover(root, top / "private")}
            self.assertEqual(found, expected)
            self.assertIn(Path(".hidden/deep/cache/run.json"), found)
            self.assertIn(Path("file-link/run.json"), found)
            self.assertIn(Path("directory-named/run.json"), found)
            self.assertNotIn(Path("directory-link/run.json"), found)
            self.assertNotIn(Path("broken-file-link/run.json"), found)

    def test_numeric_aliases_preserve_known_namespace_and_zero_padding(self):
        self.assertIn("nextqa-numeric:123", subject.keys("source:000123", simple_alias))
        self.assertIn("nextqa-numeric:123", subject.keys("/somewhere/000123.mp4", simple_alias))
        self.assertNotIn("nextqa-numeric:123", subject.keys("prefix-random-123", simple_alias))

    def test_selection_uses_ids_and_types_not_answers(self):
        rows = [{"qid": str(i), "type": kind, "answer": str(i % 5)}
                for i, kind in enumerate(("TN", "TC", "CW", "DO"))]
        selected = subject.choose_questions("123", rows)
        changed = [{**row, "answer": str((int(row["answer"]) + 1) % 5)} for row in rows]
        self.assertEqual([r["qid"] for r in selected],
                         [r["qid"] for r in subject.choose_questions("123", changed)])
        self.assertIn(selected[0]["type"], subject.TEMPORAL)
        self.assertNotIn(selected[1]["type"], subject.TEMPORAL)

    def test_one_question_source_is_held_not_duplicated(self):
        with self.assertRaisesRegex(ValueError, "fewer_than_two"):
            subject.choose_questions("123", [{"qid": "1", "type": "TN"}])

    def test_exact_content_deduplication_is_order_independent(self):
        first = {"123": {"media": {"sha256": "a" * 64}},
                 "456": {"media": {"sha256": "a" * 64}},
                 "789": {"media": {"sha256": "b" * 64}}}
        kept, discarded = subject.unique_content_sources(first)
        reordered = dict(reversed(list(first.items())))
        self.assertEqual((kept, discarded), subject.unique_content_sources(reordered))
        self.assertEqual(len(kept), 2)
        self.assertEqual(len(discarded), 1)
        self.assertEqual(len({item["media"]["sha256"] for item in kept.values()}), 2)

    def test_archive_identity_detects_ambiguous_and_unsafe_members(self):
        with tempfile.TemporaryDirectory() as name:
            archive = Path(name) / "videos.zip"
            with zipfile.ZipFile(archive, "w") as stream:
                stream.writestr("a/123.mp4", b"one")
                stream.writestr("b/000123.mp4", b"two")
            mapping, identity = subject.archive_index(archive)
            self.assertEqual(len(mapping["123"]), 2)
            self.assertEqual(len(identity["video_directory_sha256"]), 64)
            with zipfile.ZipFile(archive, "w") as stream:
                stream.writestr("../123.mp4", b"bad")
            with self.assertRaisesRegex(ValueError, "unsafe_archive"):
                subject.archive_index(archive)

    def test_staged_copy_changed_bytes_are_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            archive = root / "videos.zip"
            with zipfile.ZipFile(archive, "w") as stream:
                stream.writestr("123.mp4", b"verified content")
            copied = subject.stage_media("123", "123.mp4", archive, root / "out")
            copied.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "staged_media_changed"):
                subject.stage_media("123", "123.mp4", archive, root / "out")

    def test_count_only_run_resolves_selected_manifest_ids(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            runs = root / "runs"
            runs.mkdir()
            manifest = root / "manifest.jsonl"
            manifest.write_text('{"id":"one","video":"123.mp4","media_sha256":"' + "a" * 64 + '"}\n'
                                '{"id":"two","video":"456.mp4"}\n')
            subject.write(runs / "run.json", {"videos": 1, "ids": ["one"],
                                              "config": {"manifest": str(manifest), "split": "val"}})
            args = SimpleNamespace(manifests=[], run_roots=[str(runs)])
            result = subject.exposure_inventory(root / "out", args, simple_alias)
            self.assertIn("nextqa-numeric:123", result["sets"]["development"]["aliases"])
            self.assertNotIn("nextqa-numeric:456", result["sets"]["development"]["aliases"])
            self.assertIn("a" * 64, result["sets"]["development"]["hashes"])
            manifest.write_text("changed")
            with self.assertRaisesRegex(ValueError, "recorded_exposure_bytes_changed"):
                subject.exposure_inventory(root / "out", args, simple_alias)

    def test_truly_opaque_exposure_blocks_independence_claim(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            runs = root / "runs"
            runs.mkdir()
            subject.write(runs / "run.json", {"videos": 7, "protocol": "unknown-model-eval"})
            with self.assertRaisesRegex(ValueError, "opaque_prior_exposure"):
                subject.exposure_inventory(root / "out", SimpleNamespace(manifests=[], run_roots=[str(runs)]), simple_alias)
            self.assertFalse((root / "out/private/exposure-snapshot.json").exists())


if __name__ == "__main__":
    unittest.main()
