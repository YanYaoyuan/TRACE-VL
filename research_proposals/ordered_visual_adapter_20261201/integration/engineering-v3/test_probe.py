"""Focused A100 CPU tests; no model/media/GPU execution. Not run locally."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import probe


def update(index, arm="T"):
    return {"update": index, "all_gradients_finite": True, "lora_gradient_norm": 1.,
            "lora_delta_norm": .01, "temporal_delta_norms": {} if arm == "F" else {
                "temporal.up.weight": .01, "temporal.down.weight": .001 if index == 2 else 0.}}


class EngineeringContracts(unittest.TestCase):
    def test_honest_exactly_two_updates_and_both_adapter_projections(self):
        for arm in ("F", "T", "S"):
            probe.verify_update_summary(arm, [update(1, arm), update(2, arm)])
        for bad in ([update(1)], [update(1), update(256)], [update(1)] * 2):
            with self.assertRaises(ValueError):
                probe.verify_update_summary("T", bad)
        bad = [update(1), update(2)]
        bad[1]["temporal_delta_norms"]["temporal.down.weight"] = 0.
        with self.assertRaisesRegex(ValueError, "up_then_down"):
            probe.verify_update_summary("T", bad)

    def test_missing_nonfinite_or_zero_lora_updates_rejected(self):
        for key, value in (("all_gradients_finite", False), ("lora_gradient_norm", 0.), ("lora_delta_norm", 0.)):
            bad = [update(1), update(2)]
            bad[0][key] = value
            with self.assertRaises(ValueError):
                probe.verify_update_summary("T", bad)
        for nonfinite in (float("inf"), float("nan")):
            bad = [update(1), update(2)]
            bad[0]["lora_gradient_norm"] = nonfinite
            with self.assertRaises(ValueError):
                probe.verify_update_summary("T", bad)

    def test_tree_signature_orders_keys_and_binds_nested_optimizer_values(self):
        first = {"state": {0: {"step": 2., "moment": [1., 2.]}}, "groups": [{"lr": .001}]}
        second = {"groups": [{"lr": .001}], "state": {0: {"moment": [1., 2.], "step": 2.}}}
        tensor_digest = lambda values: "synthetic-tensor"
        self.assertEqual(probe.tree_signature(first, tensor_digest, lambda value: False),
                         probe.tree_signature(second, tensor_digest, lambda value: False))
        second["state"][0]["step"] = 3.
        self.assertNotEqual(probe.digest(probe.tree_signature(first, tensor_digest, lambda value: False)),
                            probe.digest(probe.tree_signature(second, tensor_digest, lambda value: False)))

    def test_real_core_digest_scalar_AdamW_step_and_vector_state(self):
        """A100 CPU regression for the actual zero-dimensional step failure."""
        import torch
        from trace_vl.core_vlm.train import tensor_digest

        parameter = torch.nn.Parameter(torch.tensor([1., 2.]))
        optimizer = torch.optim.AdamW([parameter], lr=.001, weight_decay=0.)
        parameter.grad = torch.tensor([1., 2.])
        optimizer.step()
        state = optimizer.state[parameter]
        self.assertEqual(state["step"].ndim, 0)
        self.assertEqual(list(state["exp_avg"].shape), [2])

        def signature(value):
            return probe.tree_signature(value, tensor_digest, torch.is_tensor)

        actual = signature(state)
        self.assertEqual(actual, signature(dict(reversed(list(state.items())))))
        scalar = signature(state["step"])
        self.assertEqual(scalar["tensor_sha256"], tensor_digest({"tensor": state["step"].reshape(-1)}))
        self.assertEqual(scalar["tensor_shape"], [])
        self.assertEqual(scalar["tensor_dtype"], str(state["step"].dtype))
        for name, changed in (("value", state["step"] + 1),
                              ("dtype", state["step"].to(torch.float64)),
                              ("shape", state["step"].reshape(1))):
            with self.subTest(name=name):
                self.assertNotEqual(scalar, signature(changed))
        # Flattening is solely a byte-view compatibility measure: original
        # layout still binds the state, while vector element order still binds
        # its actual bytes.
        self.assertEqual(scalar["tensor_sha256"], signature(state["step"].reshape(1))["tensor_sha256"])
        self.assertNotEqual(signature(state["exp_avg"]), signature(state["exp_avg"].flip(0)))
        self.assertNotEqual(signature(state["exp_avg"]), signature(state["exp_avg"].reshape(1, 2)))
        changed = copy.deepcopy(state)
        changed["exp_avg"][0] += .01
        self.assertNotEqual(actual, signature(changed))

    def test_new_json_evidence_never_overwrites(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "proof.json"
            probe.write_new(path, {"update": 2, "engineering_only": True})
            with self.assertRaises(FileExistsError):
                probe.write_new(path, {"update": 256})
            self.assertEqual(probe.read(path)["update"], 2)

    def test_engineering_manifest_checks_exact_file_coverage_and_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "probe.py").write_text("fixture only\n")
            proof = {"files": {"probe.py": probe.sha(root / "probe.py")}}
            probe.write_new(root / "source-manifest.json", proof)
            expected = probe.sha(root / "source-manifest.json")
            self.assertEqual(probe.authenticate_manifest(root, expected), proof)
            (root / "unexpected.py").write_text("extra\n")
            with self.assertRaisesRegex(ValueError, "coverage"):
                probe.authenticate_manifest(root, expected)
            (root / "unexpected.py").unlink()
            (root / "probe.py").write_text("tampered\n")
            with self.assertRaisesRegex(ValueError, "file_differs"):
                probe.authenticate_manifest(root, expected)

    def test_selection_uses_metadata_and_id_order_not_question_or_answer(self):
        rows = [{"id": str(index).zfill(4), "video": "/PRIVATE/source" + str(index), "split": "train",
                 "mixture_family": "general" if index < 2048 else "temporal",
                 "question": "do not consult", "answer": index % 2} for index in range(4096)]
        class Media:
            def get(self, video):
                return {"metadata": {"ordinal": int(video.removeprefix("/PRIVATE/source"))}, "sha256": "fixed"}
        def blocks(row, metadata, maximum):
            return (64 if metadata["ordinal"] >= 2 else 10), 128
        with patch.object(probe, "sha", return_value="fixed"):
            selected, _, selection = probe.select_first_long(rows, Media(), blocks)
            altered = copy.deepcopy(rows)
            for row in altered:
                row["answer"], row["question"] = "different", "changed"
            again, _, _ = probe.select_first_long(altered, Media(), blocks)
        self.assertEqual(selected["id"], "0002")
        self.assertEqual(again["id"], selected["id"])
        self.assertEqual(selection["candidates_inspected"], 3)

    def test_selection_requires_all_train_rows_and_does_not_fall_back(self):
        rows = [{"id": str(index), "video": "/private", "split": "train",
                 "mixture_family": "general" if index < 2048 else "temporal"} for index in range(4096)]
        class Media:
            def get(self, video):
                return {"metadata": {}, "sha256": "fixed"}
        with self.assertRaisesRegex(ValueError, "first64"):
            probe.select_first_long(rows, Media(), lambda *args: (4, 8))
        with self.assertRaisesRegex(ValueError, "population"):
            probe.select_first_long(rows[:-1], Media(), lambda *args: (64, 128))

    def test_no_gpu_or_model_import_at_helper_import_time(self):
        import ast
        tree = ast.parse(Path(probe.__file__).read_text())
        names = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                names.update(item.name.split(".")[0] for item in node.names)
            if isinstance(node, ast.ImportFrom):
                names.add((node.module or "").split(".")[0])
        self.assertTrue(names.isdisjoint({"torch", "transformers", "trace_vl"}))


if __name__ == "__main__":
    unittest.main()
