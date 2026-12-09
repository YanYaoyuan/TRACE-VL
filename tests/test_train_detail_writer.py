"""Small synthetic CPU tests; none of these fixtures are real teacher labels."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import torch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/train_detail_writer.py"
SPEC = importlib.util.spec_from_file_location("test_train_detail_writer_entry", SCRIPT)
TRAINER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TRAINER)


def write(path, value):
    Path(path).write_text(json.dumps(value))


def pin(path):
    return {"path": str(Path(path).resolve()), "sha256": TRAINER.sha(path)}


class WriterTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.manifest_path = self.root / "labels.json"
        teacher = self.root / "teacher"
        (teacher / "adapter").mkdir(parents=True)
        for name in ("training.pt", "adapter/adapter_config.json", "adapter/adapter_model.safetensors"):
            (teacher / name).write_bytes(("synthetic-test-parent-"+name).encode())
        write(teacher / "complete.json", {"adapter_sha256": "a"*64,
            "files": {name: TRAINER.sha(teacher / name) for name in
                ("training.pt", "adapter/adapter_config.json", "adapter/adapter_model.safetensors")}})
        source_file = self.root / "synthetic-source.py"
        source_file.write_text("# Synthetic fixture; no model code or teacher run.\n")
        source_pins = {role: pin(source_file) for role in TRAINER.SOURCE_ROLES}
        source_pins["detail_writer"] = pin(TRAINER.WRITER)
        paths = []
        for index in range(3):
            media = self.root / ("synthetic-media-"+str(index)+".bin")
            media.write_bytes(("synthetic source bytes "+str(index)).encode()); paths.append(media)
        self.media_paths = paths
        heldout = self.root / "heldout.json"
        write(heldout, {"schema": "trace-detail-writer-heldout-sources-v1", "complete": True,
            "split": "val", "sources": [pin(paths[2])]})
        generator = torch.Generator().manual_seed(91)
        groups, training = [], []
        for index, source_index in enumerate((0, 0, 1)):
            observation = {"source_sha256": TRAINER.sha(paths[source_index]), "cutoff_seconds": 4.+index,
                "frame_indices": list(range(8)), "frame_times": [i*.5 for i in range(8)],
                "pixels": 65536, "grids": [[4, 4]]*4,
                "producer_sha256": source_pins["visual_producer_release"]["sha256"],
                "sampling_policy": "native-uniform-causal-cap128-min4-v1"}
            questions = [f"synthetic-train-{index}-{q}" for q in range(3)]
            for question in questions:
                training.append({"id": question, "split": "train", "video": str(paths[source_index])})
            delta = torch.randn(3, 32, generator=generator)*.1
            delta[2, :8] += .8
            groups.append({"complete": True, "split": "train", "exact_observation_id": TRAINER.digest(observation),
                "observation": observation, "question_ids": questions, "label_step_indices": [0, 1],
                "steps": [{"step_index": i, "grid": [4, 4],
                    "tokens": torch.randn(16, 8, generator=generator)} for i in (0, 1)],
                "reference_nll": torch.full((3,), 3.), "removed_nll": 3.+delta})
        self.shard_path = self.root / "synthetic-labels.pt"
        self.payload = {"schema": "trace-detail-writer-label-shard-v1", "complete": True,
                        "split": "train", "groups": groups}
        torch.save(self.payload, self.shard_path)
        training_path = self.root / "train.jsonl"
        training_path.write_text("".join(json.dumps(row)+"\n" for row in training))
        media_index = self.root / "media-index.json"
        write(media_index, {"videos": {str(path): {"sha256": TRAINER.sha(path)} for path in paths[:2]}})
        self.manifest = {"schema": "trace-detail-writer-label-manifest-v1", "complete": True,
            "split": "train", "hidden_size": 8, "teacher_reference": "full-native-all-prefix-v1",
            "E_Q_enabled": False, "parent": {"checkpoint": str(teacher),
                "complete_sha256": TRAINER.sha(teacher / "complete.json"), "parameter_sha256": "a"*64},
            "source_pins": source_pins, "training_manifest": pin(training_path),
            "training_media_index": pin(media_index), "train_sources": [pin(path) for path in paths[:2]],
            "heldout_source_binding": pin(heldout),
            "selection": {"uses_response_correctness": False, "rule": "synthetic-test-only"},
            "label_sampling": {"rule": "uniform-old-step-indices-floor-v1", "steps_per_observation": 2,
                "selection_uses_labels_or_correctness": False},
            "shards": [{**pin(self.shard_path), "group_ids": [g["exact_observation_id"] for g in groups]}]}
        self.publish()

    def tearDown(self):
        self.temporary.cleanup()

    def publish(self):
        write(self.manifest_path, self.manifest)

    def rewrite_shard(self):
        torch.save(self.payload, self.shard_path)
        self.manifest["shards"][0].update(pin(self.shard_path)); self.publish()

    def groups(self):
        manifest, sources, ids, membership = TRAINER.authenticate_manifest(self.manifest_path)
        return TRAINER.load_groups(manifest, sources, ids, membership, torch)

    def run_training(self, name, arm="mean", **kwargs):
        return TRAINER.train(self.manifest_path, self.root / name, arm,
            updates=4, batch_size=2, save_every=2, **kwargs)

    def test_missing_or_incomplete_real_labels_fail_before_training(self):
        with self.assertRaises(FileNotFoundError):
            TRAINER.authenticate_manifest(self.root / "absent.json")
        self.manifest["complete"] = False; self.publish()
        with self.assertRaisesRegex(ValueError, "complete_TRAIN"):
            self.run_training("must-not-run")
        self.assertFalse((self.root / "must-not-run").exists())

    def test_heldout_actual_source_bytes_overlap_is_rejected(self):
        path = Path(self.manifest["heldout_source_binding"]["path"])
        heldout = TRAINER.read(path); heldout["sources"] = [pin(self.media_paths[0])]
        write(path, heldout); self.manifest["heldout_source_binding"] = pin(path); self.publish()
        with self.assertRaisesRegex(ValueError, "source_bytes_overlap"):
            TRAINER.authenticate_manifest(self.manifest_path)

    def test_changed_parent_or_shard_bytes_are_rejected(self):
        with self.shard_path.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "pinned_file_missing_or_changed"):
            TRAINER.authenticate_manifest(self.manifest_path)

    def test_exact_prefix_identity_nonTRAIN_ID_and_incomplete_region_labels_fail(self):
        original = self.payload["groups"][0]
        original["observation"]["cutoff_seconds"] += .125; self.rewrite_shard()
        with self.assertRaisesRegex(ValueError, "prefix_identity"):
            self.groups()
        original["observation"]["cutoff_seconds"] -= .125
        original["question_ids"][0] = "not-in-saved-TRAIN"; self.rewrite_shard()
        with self.assertRaisesRegex(ValueError, "original_TRAIN"):
            self.groups()
        original["question_ids"][0] = "synthetic-train-0-0"
        original["removed_nll"] = original["removed_nll"][:, :-1]; self.rewrite_shard()
        with self.assertRaisesRegex(ValueError, "reference_and_removed"):
            self.groups()

    def test_source_then_observation_equal_objective_and_complete_group_permutations(self):
        groups = self.groups()
        weights = TRAINER.source_observation_weights(groups)
        by_source = {}
        for key, group in groups.items():
            by_source.setdefault(group["observation"]["source_sha256"], []).append(weights[key])
        self.assertEqual(sorted(sorted(v) for v in by_source.values()), [[.75, .75], [1.5]])
        ids = sorted(groups)
        order = [key for update in range(3) for key in TRAINER.batch_group_ids(ids, 17, update, 1)]
        self.assertEqual(sorted(order), ids)
        self.assertEqual(order, [key for update in range(3) for key in TRAINER.batch_group_ids(ids, 17, update, 1)])

    def test_mean_and_tail_have_same_init_recipe_order_optimizer_but_distinct_targets(self):
        mean = self.run_training("mean", "mean")
        tail = self.run_training("tail", "upper_tail")
        a, b = TRAINER.read(self.root / "mean/run.json"), TRAINER.read(self.root / "tail/run.json")
        self.assertEqual(a["initial_parameter_sha256"], b["initial_parameter_sha256"])
        self.assertEqual(a["matched_recipe_sha256"], b["matched_recipe_sha256"])
        self.assertEqual(mean["actual_order_sha256"], tail["actual_order_sha256"])
        self.assertNotEqual(mean["parameter_sha256"], tail["parameter_sha256"])
        self.assertFalse(mean["QA_or_benchmark_gain_claimed"])

    def test_full_optimizer_RNG_resume_matches_uninterrupted_actual_parameter_bytes(self):
        full = self.run_training("uninterrupted")
        stopped = self.run_training("resumed", stop_after=2)
        self.assertFalse(stopped["complete"])
        resumed = self.run_training("resumed")
        self.assertTrue(resumed["complete"])
        self.assertEqual(full["parameter_sha256"], resumed["parameter_sha256"])
        self.assertEqual(full["actual_order_sha256"], resumed["actual_order_sha256"])
        a = torch.load(Path(full["checkpoint"]) / "training.pt", weights_only=True)
        b = torch.load(Path(resumed["checkpoint"]) / "training.pt", weights_only=True)
        self.assertEqual(a["metrics"], b["metrics"])
        torch.testing.assert_close(a["torch_rng"], b["torch_rng"], rtol=0, atol=0)
        self.assertEqual(a["python_rng"], b["python_rng"])
        for parameter, state in a["optimizer"]["state"].items():
            for key, value in state.items():
                torch.testing.assert_close(value, b["optimizer"]["state"][parameter][key], rtol=0, atol=0)

    def test_checkpoint_corruption_prevents_resume(self):
        stopped = self.run_training("corrupt", stop_after=2)
        with (Path(stopped["checkpoint"]) / "training.pt").open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checkpoint_identity_or_bytes_changed"):
            self.run_training("corrupt")


if __name__ == "__main__":
    unittest.main()
