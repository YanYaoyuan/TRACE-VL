"""A100-only CPU controller contracts; no Torch, model, GPU or media work.

Authored without execution. Run only after staging controller.py/protocol.json
on A100; command construction is inspected without launching subprocesses.
"""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("ordered_phase_controller", _ROOT / "controller.py")
c = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(c)


def protocol():
    return json.loads((_ROOT / "protocol.json").read_text())


def probe_receipt(config):
    receipt = {"protocol": config["probe"]["protocol"], "complete": True, "passed": True,
        "engineering_only": True, "full_pilot_completed": False, "full_pilot_eligible": False,
        "official_quality_score": False, "benchmark_questions_read": 0,
        "release_id": c.RELEASE, "probe_sha256": config["probe"]["probe_sha256"],
        "parent_parameter_sha256": c.PARENT_DIGEST, "same_T_S_initial_parameters": True,
        "arms": {}}
    for arm in c.ARMS:
        updates = []
        for number in (1, 2):
            updates.append({"update": number, "all_gradients_finite": True,
                "lora_gradient_norm": 1., "lora_delta_norm": .01,
                "temporal_delta_norms": {} if arm == "F" else {
                    "temporal.up.weight": .01, "temporal.down.weight": 0. if number == 1 else .001}})
        receipt["arms"][arm] = {"checkpoint_update": 2, "zero_parity": {"passed": True},
            "initialization": {"parent_lora_exact": True, "loaded_lora_sha256": c.PARENT_DIGEST},
            "roundtrip": {key: True for key in ("exact_checkpoint_copy", "parameters_exact",
                "optimizer_exact", "RNG_exact", "teacher_full_vocabulary_exact", "targets_EOS_exact")},
            "updates": updates}
    return receipt


def option(argv, key):
    return argv[argv.index(key) + 1]


class ControllerContracts(unittest.TestCase):
    def test_reviewed_v3_probe_protocol_is_pinned_without_claiming_full_pilot(self):
        config = protocol()
        self.assertEqual(config["probe"]["protocol"], "ordered-actual-train-single-gpu-engineering-v3")
        self.assertEqual(config["source_release"], c.RELEASE)
        self.assertEqual(config["common_parent"]["adapter_sha256"], c.PARENT_DIGEST)
        receipt = probe_receipt(config)
        proof = c.validate_probe(receipt, config)
        self.assertTrue(proof["passed"])
        self.assertTrue(proof["engineering_only"])
        self.assertEqual(proof["actual_updates_per_arm"], 2)
        self.assertFalse(receipt["full_pilot_completed"])
        self.assertFalse(receipt["full_pilot_eligible"])

    def test_probe_rejects_incomplete_quality_exposure_and_wrong_source_or_parent(self):
        config = protocol()
        changes = {"complete": False, "passed": False, "engineering_only": False,
            "full_pilot_completed": True, "full_pilot_eligible": True, "official_quality_score": True,
            "benchmark_questions_read": 1, "release_id": "0" * 64, "probe_sha256": "0" * 64,
            "parent_parameter_sha256": "0" * 64, "same_T_S_initial_parameters": False}
        for key, value in changes.items():
            receipt = probe_receipt(config)
            receipt[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.validate_probe(receipt, config)

    def test_all_three_arms_and_exactly_two_actual_updates_are_required(self):
        config = protocol()
        for corruption in ("missing_arm", "extra_arm", "one_update", "wrong_update", "wrong_checkpoint"):
            receipt = probe_receipt(config)
            if corruption == "missing_arm":
                del receipt["arms"]["F"]
            elif corruption == "extra_arm":
                receipt["arms"]["other"] = copy.deepcopy(receipt["arms"]["F"])
            elif corruption == "one_update":
                receipt["arms"]["T"]["updates"] = receipt["arms"]["T"]["updates"][:1]
            elif corruption == "wrong_update":
                receipt["arms"]["T"]["updates"][1]["update"] = 256
            else:
                receipt["arms"]["T"]["checkpoint_update"] = 256
            with self.subTest(corruption=corruption), self.assertRaises(ValueError):
                c.validate_probe(receipt, config)

    def test_probe_requires_real_finite_qa_updates_and_up_then_down_movement(self):
        config = protocol()
        for corruption in ("nonfinite_lora", "zero_lora_delta", "no_qa_gradient", "zero_up", "zero_down"):
            receipt = probe_receipt(config)
            update = receipt["arms"]["T"]["updates"]
            if corruption == "nonfinite_lora":
                update[0]["lora_gradient_norm"] = float("inf")
            elif corruption == "zero_lora_delta":
                update[0]["lora_delta_norm"] = 0.
            elif corruption == "no_qa_gradient":
                update[0]["all_gradients_finite"] = False
            elif corruption == "zero_up":
                update[0]["temporal_delta_norms"]["temporal.up.weight"] = 0.
            else:
                update[1]["temporal_delta_norms"]["temporal.down.weight"] = 0.
            with self.subTest(corruption=corruption), self.assertRaises(ValueError):
                c.validate_probe(receipt, config)

    def test_probe_requires_every_roundtrip_component_and_initial_parity(self):
        config = protocol()
        for key in ("exact_checkpoint_copy", "parameters_exact", "optimizer_exact", "RNG_exact",
                    "teacher_full_vocabulary_exact", "targets_EOS_exact"):
            receipt = probe_receipt(config)
            receipt["arms"]["S"]["roundtrip"][key] = False
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.validate_probe(receipt, config)
        receipt = probe_receipt(config)
        receipt["arms"]["T"]["zero_parity"]["passed"] = False
        with self.assertRaises(ValueError):
            c.validate_probe(receipt, config)

    def test_training_commands_separate_two_update_engineering_from_fresh_full_run(self):
        stage = Path("/private/stage with spaces")
        with patch.dict(os.environ, {"TRACE_STOP_AFTER": "2"}), patch.object(c.subprocess, "Popen") as spawn:
            short, short_env = c.command_train(stage, Path("/private/engineering-ddp"), "T", engineering=True)
            full, full_env = c.command_train(stage, Path("/private/full-pilot"), "T", engineering=False)
        spawn.assert_not_called()
        self.assertEqual(short, ["bash", str(stage / "launch_arm.sh"), "T"])
        self.assertEqual(full, short)
        self.assertEqual(short_env["TRACE_STOP_AFTER"], "2")
        self.assertNotIn("TRACE_STOP_AFTER", full_env)
        self.assertNotEqual(short_env["TRACE_ORDERED_ROOT"], full_env["TRACE_ORDERED_ROOT"])
        for env in (short_env, full_env):
            self.assertEqual(env["USE_HUB_KERNELS"], "NO")
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            self.assertEqual(env["PYTHONDONTWRITEBYTECODE"], "1")
            self.assertEqual(env["TRACE_WANDB"], "0")
        with self.assertRaises(ValueError):
            c.command_train(stage, Path("/private/full-pilot"), "T", engineering=True)
        with self.assertRaises(ValueError):
            c.command_train(stage, Path("/private/engineering-ddp"), "unknown")

    def test_evaluation_commands_keep_exact_complete_populations_and_four_logical_shards(self):
        config = protocol()
        stage, root = Path("/private/stage"), Path("/private/full-pilot")
        for dataset, count in (("nextqa", 1744), ("ovo", 674)):
            for arm in c.ARMS:
                for shard in range(4):
                    argv, env = c.command_evaluate(stage, root, dataset, arm, shard, protocol=config)
                    self.assertEqual(option(argv, "--ordered-arm"), arm)
                    self.assertEqual(option(argv, "--expected-count"), str(count))
                    self.assertEqual(option(argv, "--checkpoint"), str(root / "train" / arm / "checkpoint-000256"))
                    self.assertEqual(option(argv, "--out"), str(root / "eval" / dataset / arm))
                    self.assertEqual(option(argv, "--feature-cache"), str(root / "eval-features"))
                    self.assertEqual(option(argv, "--max-new-tokens"), "8")
                    self.assertEqual(option(argv, "--steps"), "64")
                    self.assertEqual(option(argv, "--shards"), "4")
                    self.assertEqual(option(argv, "--shard"), str(shard))
                    self.assertEqual(option(argv, "--device"), "cuda:0")
                    self.assertEqual(env["CUDA_VISIBLE_DEVICES"], str(shard))
                    self.assertEqual(env["PYTHONPATH"], str(stage / "source/src"))
                    self.assertNotIn("--limit", argv)
                    self.assertNotIn("--question-limit-per-shard", argv)
                    self.assertNotIn("--report-only", argv)

    def test_unknown_evaluation_arm_dataset_or_shard_is_rejected(self):
        config = protocol()
        for dataset, arm, shard in (("subset", "T", 0), ("nextqa", "other", 0),
                                     ("nextqa", "T", -1), ("nextqa", "T", 4)):
            with self.subTest(dataset=dataset, arm=arm, shard=shard), self.assertRaises(ValueError):
                c.command_evaluate(Path("/stage"), Path("/root"), dataset, arm, shard, protocol=config)

    def test_protocol_keeps_full_six_population_gate_and_fixed_effects(self):
        config = protocol()
        self.assertEqual(config["training"]["arms"], ["T", "S", "F"])
        self.assertEqual(config["training"]["updates"], 256)
        self.assertEqual(config["training"]["presentations"], 4096)
        self.assertFalse(config["training"]["choose_best_step"])
        self.assertTrue(config["evaluation"]["all_six_before_quality"])
        self.assertEqual({key: value["questions"] for key, value in config["evaluation"]["datasets"].items()},
                         {"nextqa": 1744, "ovo": 674})
        self.assertFalse(config["privacy"]["partial_quality_reads"])
        self.assertFalse(config["privacy"]["training_loss_headlines"])
        self.assertIn("T-minus-F AND T-minus-S", config["analysis"]["primary"])
        self.assertIn(">=1 percentage point", config["analysis"]["practical_gate"])
        self.assertIn(">-1 percentage point", config["analysis"]["OVO_guardrail"])
        self.assertEqual(config["analysis"]["paired_source_cluster_bootstrap"],
            {"draws": 4000, "seed": 23, "question_weighted": True, "confidence": .95})
        self.assertNotEqual(config["engineering_root"], config["quality_root"])

    def test_helper_import_surface_is_stdlib_only_and_starts_no_processes(self):
        tree = ast.parse((_ROOT / "controller.py").read_text())
        imports = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.add((node.module or "").split(".")[0])
        self.assertTrue(imports.isdisjoint({"torch", "transformers", "peft", "trace_vl", "numpy"}))

    def test_ddp_phase_requires_complete_three_arm_four_rank_audit_without_quality(self):
        audit = {"complete": True, "passed": True, "target_update": 2, "source_release": c.RELEASE,
            "world_size": 4, "same_initial_LoRA": True, "T_S_same_initial_adapter": True,
            "same_complete_schedule": True, "same_actual_ID_order": True, "quality_read": False,
            "schedule_sha256": "f" * 64, "audit_source_sha256": c.sha(_ROOT / "audit_training.py"),
            "arms": {}}
        required = ("serialized_parameters_finite", "full_and_group_digests_verified",
            "four_rank_RNG_states_present", "four_rank_initial_QA_parity",
            "rank_parameter_equality_enforced_by_pinned_checkpoint_writer")
        for arm in c.ARMS:
            audit["arms"][arm] = {"passed": True, "updates": 2, "presentations": 32,
                **{key: True for key in required}, "individual_adapter_movement_verified": arm != "F",
                "parameter_sha256": "a" * 64, "complete_sha256": "b" * 64}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "training-audit-000002.json"

            def publish(value):
                path.write_text(json.dumps(value))

            publish(audit)
            self.assertTrue(c.audit_ddp(root, release=c.RELEASE)["passed"])
            changes = [("complete", False), ("passed", False), ("target_update", 256),
                ("source_release", "0" * 64), ("world_size", 1), ("same_initial_LoRA", False),
                ("T_S_same_initial_adapter", False), ("same_complete_schedule", False),
                ("same_actual_ID_order", False), ("quality_read", True)]
            for key, value in changes:
                bad = copy.deepcopy(audit)
                bad[key] = value
                publish(bad)
                with self.subTest(field=key), self.assertRaises(ValueError):
                    c.audit_ddp(root, release=c.RELEASE)
            for key in ("passed", *required, "individual_adapter_movement_verified"):
                bad = copy.deepcopy(audit)
                bad["arms"]["T"][key] = False
                publish(bad)
                with self.subTest(arm_field=key), self.assertRaises(ValueError):
                    c.audit_ddp(root, release=c.RELEASE)
            for key, value in (("updates", 1), ("presentations", 16)):
                bad = copy.deepcopy(audit)
                bad["arms"]["S"][key] = value
                publish(bad)
                with self.subTest(arm_field=key), self.assertRaises(ValueError):
                    c.audit_ddp(root, release=c.RELEASE)
            bad = copy.deepcopy(audit)
            del bad["arms"]["F"]
            publish(bad)
            with self.assertRaises(ValueError):
                c.audit_ddp(root, release=c.RELEASE)


if __name__ == "__main__":
    unittest.main()
