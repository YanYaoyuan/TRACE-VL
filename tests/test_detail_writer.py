"""CPU mechanics for TRAIN utility supervision, not a model-quality claim."""
import inspect
import unittest

import torch

from trace_vl.core_vlm.detail_writer import (
    QueryBlindDetailWriter,
    aggregate_region_scores,
    detail_writer_loss,
    observation_group_tail_targets,
)


class DetailWriterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.writer = QueryBlindDetailWriter(8)
        self.tokens = torch.randn(64, 8)
        self.deltas = torch.tensor([[0., 1., -3., 0.], [0., 2., -2., 0.], [12., 3., -1., 0.]])
        self.observations = ["exact-prefix-same-frames-cutoff"] * 3
        self.questions = ["train-q1", "train-q2", "train-q3"]

    def targets(self, deltas=None, **kwargs):
        return observation_group_tail_targets(
            self.deltas if deltas is None else deltas, self.observations,
            self.questions, split="train", **kwargs)

    def test_writer_api_contains_no_question_answer_age_or_timestamp(self):
        self.assertEqual(tuple(inspect.signature(self.writer.forward).parameters), ("tokens", "grid"))
        self.assertEqual(self.writer(self.tokens, (8, 8)).shape, (64,))
        self.assertEqual(self.writer.region_scores(self.tokens, (8, 8)).shape, (16,))
        with self.assertRaises(TypeError):
            self.writer(self.tokens, (8, 8), question="What happened?")
        with self.assertRaises(TypeError):
            self.writer(self.tokens, (8, 8), age=300)

    def test_patch_scores_are_permutation_equivariant_without_hidden_spatial_prior(self):
        permutation = torch.randperm(64)
        expected = self.writer(self.tokens, (8, 8))[permutation]
        actual = self.writer(self.tokens[permutation], (8, 8))
        torch.testing.assert_close(actual, expected)

    def test_feature_scale_and_projection_have_separate_normalizers(self):
        self.assertIsInstance(self.writer.feature_norm, torch.nn.LayerNorm)
        self.assertIsInstance(self.writer.projection_norm, torch.nn.LayerNorm)
        original = self.writer(self.tokens, (8, 8))
        scaled = self.writer(self.tokens*100. + 37., (8, 8))
        torch.testing.assert_close(scaled, original, atol=1e-4, rtol=1e-4)

    def test_region_aggregation_uses_actual_nondivisible_integer_bins(self):
        native = torch.arange(35., requires_grad=True)
        actual = aggregate_region_scores(native, (5, 7), region_grid=(2, 3))
        expected = torch.tensor([4., 6., 8.5, 21.5, 23.5, 26.])
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        self.assertTrue(bool(torch.isfinite(native.grad).all()))
        self.assertTrue(bool((native.grad > 0).all()))

    def test_fractional_tail_on_three_questions_is_not_top_two_mean(self):
        actual = self.targets(tail_fraction=.5)
        expected = torch.tensor([8., 8./3., -4./3., 0.])
        torch.testing.assert_close(actual, expected)
        self.assertNotEqual(float(actual[0]), 6.)
        self.assertLess(float(actual[2]), 0.)

    def test_mean_control_preserves_signed_utilities_and_matches_full_tail(self):
        mean = self.targets(aggregation="mean")
        torch.testing.assert_close(mean, torch.tensor([4., 2., -2., 0.]))
        torch.testing.assert_close(mean, self.targets(tail_fraction=1.))
        self.assertGreater(float(self.targets()[0]), float(mean[0]))

    def test_question_permutation_leaves_observation_target_unchanged(self):
        permutation = [2, 0, 1]
        for aggregation in ("upper_tail", "mean"):
            actual = observation_group_tail_targets(self.deltas[permutation],
                [self.observations[i] for i in permutation],
                [self.questions[i] for i in permutation], split="train", aggregation=aggregation)
            torch.testing.assert_close(actual, self.targets(aggregation=aggregation), rtol=0, atol=0)

    def test_group_requires_reused_exact_observation_and_unique_train_questions(self):
        cases = (
            (self.deltas[:1], self.observations[:1], self.questions[:1], "train"),
            (self.deltas, ["prefix-A", "prefix-A", "prefix-B"], self.questions, "train"),
            (self.deltas, self.observations, ["q1", "q1", "q2"], "train"),
            (self.deltas, self.observations, self.questions, "val"),
            (self.deltas, self.observations, self.questions, "test"),
        )
        for deltas, observations, questions, split in cases:
            with self.subTest(split=split, observations=observations, questions=questions):
                with self.assertRaises(ValueError):
                    observation_group_tail_targets(deltas, observations, questions, split=split)

    def test_bad_teacher_shape_identity_fraction_and_nonfinite_are_rejected(self):
        with self.assertRaises(ValueError):
            observation_group_tail_targets(self.deltas, self.observations[:-1], self.questions, split="train")
        with self.assertRaises(ValueError):
            observation_group_tail_targets(self.deltas, self.observations, ["", "q2", "q3"], split="train")
        for fraction in (0., -1., 1.01, float("nan"), True):
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                self.targets(tail_fraction=fraction)
        broken = self.deltas.clone()
        broken[0, 0] = float("inf")
        with self.assertRaises(ValueError):
            self.targets(broken)

    def test_huber_supervision_updates_real_writer_parameters_without_teacher_gradient(self):
        teacher = torch.randn(3, 16, requires_grad=True)
        target = observation_group_tail_targets(teacher, self.observations, self.questions, split="train")
        self.assertFalse(target.requires_grad)
        self.assertIsNone(target.grad_fn)
        before = {name: parameter.detach().clone() for name, parameter in self.writer.named_parameters()}
        optimizer = torch.optim.SGD(self.writer.parameters(), lr=.05)
        scores = self.writer.region_scores(self.tokens, (8, 8))
        loss = detail_writer_loss(scores, target)
        optimizer.zero_grad()
        loss.backward()
        self.assertIsNone(teacher.grad)
        gradients = [parameter.grad for parameter in self.writer.parameters()]
        self.assertTrue(all(grad is not None and bool(torch.isfinite(grad).all()) for grad in gradients))
        self.assertGreater(sum(float(grad.abs().sum()) for grad in gradients), 0.)
        self.assertGreater(float(self.writer.projection.weight.grad.abs().sum()), 0.)
        self.assertGreater(float(self.writer.score.weight.grad.abs().sum()), 0.)
        optimizer.step()
        for name in ("projection.weight", "score.weight"):
            self.assertFalse(torch.equal(dict(self.writer.named_parameters())[name].detach(), before[name]))

    def test_centered_ranking_is_shift_invariant_and_rewards_correct_order(self):
        target = torch.tensor([-2., 0., 4.], requires_grad=True)
        ordered = torch.tensor([-1., 0., 2.], requires_grad=True)
        good = detail_writer_loss(ordered, target, kind="centered_ranking")
        bad = detail_writer_loss(-ordered, target, kind="centered_ranking")
        self.assertLess(float(good), float(bad))
        shifted = detail_writer_loss(ordered + 11., target - 7., kind="centered_ranking")
        torch.testing.assert_close(good, shifted)
        good.backward()
        self.assertTrue(bool(torch.isfinite(ordered.grad).all()))
        self.assertGreater(float(ordered.grad.abs().sum()), 0.)
        self.assertIsNone(target.grad)

    def test_all_tied_ranking_is_finite_graph_connected_zero(self):
        scores = torch.tensor([.2, -.1, .7], requires_grad=True)
        loss = detail_writer_loss(scores, torch.ones(3), kind="centered_ranking")
        self.assertEqual(float(loss), 0.)
        loss.backward()
        torch.testing.assert_close(scores.grad, torch.zeros(3))

    def test_huber_uses_signed_values_and_detaches_direct_targets(self):
        target = torch.tensor([-3., -1., 2.], requires_grad=True)
        prediction = torch.tensor([-3., -1., 2.], requires_grad=True)
        self.assertEqual(float(detail_writer_loss(prediction, target)), 0.)
        wrong_sign = detail_writer_loss(-prediction, target)
        self.assertGreater(float(wrong_sign), 0.)
        wrong_sign.backward()
        self.assertIsNone(target.grad)
        self.assertTrue(bool(torch.isfinite(prediction.grad).all()))


if __name__ == "__main__":
    unittest.main()
