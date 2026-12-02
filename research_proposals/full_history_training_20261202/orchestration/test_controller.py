"""Small A100-only stdlib gates for the paired queue; no project imports."""
import copy
from pathlib import Path
import unittest

from controller import ARMS, EVAL_CONFIGS, eval_command, read, train_command, validate_audit


class QueueContracts(unittest.TestCase):
    def setUp(self):
        self.protocol = read(Path(__file__).with_name("protocol.json"))

    def test_engineering_preserves_full_schedule_and_has_separate_outputs(self):
        for arm in ARMS:
            command, env = train_command(self.protocol, "/data/example-engineering", arm, engineering=True)
            self.assertEqual(command[command.index("--updates") + 1], "256")
            self.assertEqual(command[command.index("--stop-after") + 1], "2")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1,2,3")
        with self.assertRaisesRegex(ValueError, "separate_engineering_root_required"):
            train_command(self.protocol, "/data/quality", "full", engineering=True)

    def test_common_parent_and_schedule_but_declared_geometry_changes(self):
        commands = {arm: train_command(self.protocol, "/data/quality", arm)[0] for arm in ARMS}
        for flag in ("--init-checkpoint", "--manifest", "--training-media-index", "--seed", "--updates", "--lr", "--accumulation"):
            self.assertEqual(commands["full"][commands["full"].index(flag) + 1], commands["grid"][commands["grid"].index(flag) + 1])
        self.assertEqual(commands["full"][commands["full"].index("--recent-dense-steps") + 1], "0")
        self.assertEqual(commands["grid"][commands["grid"].index("--recent-dense-steps") + 1], "2")
        self.assertEqual(ARMS, ("full", "grid"))

    def test_cross_read_is_preplanned_and_reverse_config_rejected(self):
        self.assertEqual(set(EVAL_CONFIGS), {("full", "full"), ("grid", "full"), ("grid", "grid")})
        command, _env = eval_command("/stage", "/protocol.json", self.protocol, "/quality", "nextqa", "grid", "full", 2)
        self.assertIn("/quality/eval/nextqa/grid_full", command)
        self.assertIn("/quality/train/grid/checkpoint-000256", command)
        with self.assertRaisesRegex(ValueError, "unknown_evaluation_population"):
            eval_command("/stage", "/protocol.json", self.protocol, "/quality", "nextqa", "full", "grid", 0)

    def test_missing_or_unpaired_training_proof_cannot_admit_training(self):
        proof = {"complete": True, "passed": True, "target_update": 2, "model_release_id": "release",
                 "same_initial_LoRA": True, "same_complete_schedule": True, "same_actual_ID_order": True,
                 "quality_read": False, "arms": {arm: {"passed": True, "updates": 2} for arm in ARMS}}
        validate_audit(proof, 2, "release")
        for key in ("same_initial_LoRA", "same_complete_schedule", "same_actual_ID_order"):
            broken = copy.deepcopy(proof)
            broken[key] = False
            with self.assertRaisesRegex(ValueError, "paired_training_audit_required"):
                validate_audit(broken, 2, "release")
        with self.assertRaisesRegex(ValueError, "paired_training_audit_required"):
            validate_audit(proof, 256, "release")


if __name__ == "__main__":
    unittest.main()
