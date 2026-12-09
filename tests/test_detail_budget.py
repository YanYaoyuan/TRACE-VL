"""Semantic budget, spatial preservation and tail-risk checks; CPU only."""
import unittest

import torch

from trace_vl.core_vlm.detail_budget import detail_budget_pool, source_balanced_tail_excess


class DetailBudgetTests(unittest.TestCase):
    def test_already_budget_sized_grid_is_exact_identity(self):
        x = torch.arange(16*3, dtype=torch.float32).reshape(16, 3)
        result = detail_budget_pool(x, (4, 4))
        self.assertIs(result.tokens, x)
        self.assertTrue(torch.equal(result.source_indices, torch.arange(16)))

    def test_fixed_budget_native_detail_and_order_on_nondivisible_grid(self):
        x = torch.arange(7*9*5, dtype=torch.float32).reshape(63, 5)
        result = detail_budget_pool(x, (7, 9))
        self.assertEqual(tuple(result.tokens.shape), (16, 5))
        self.assertEqual(int(result.is_detail.sum()), 12)
        self.assertEqual(len(result.source_indices.unique()), 16)
        self.assertTrue(torch.equal(result.tokens[result.is_detail],
                                    x[result.source_indices[result.is_detail]]))
        self.assertTrue(torch.equal(result.rows*9+result.cols, result.source_indices))
        self.assertTrue(bool(torch.all(result.source_indices[1:] > result.source_indices[:-1])))
        cells = []
        for rr, cc in zip(result.rows[result.is_detail], result.cols[result.is_detail]):
            cells.append((next(i for i in range(4) if i*7//4 <= rr < (i+1)*7//4),
                          next(i for i in range(4) if i*9//4 <= cc < (i+1)*9//4)))
        self.assertEqual(len(set(cells)), 12)

    def test_static_distinctive_patch_can_survive_without_motion(self):
        x = torch.zeros(8*8, 4)
        x[:, 0] = 1
        x[0] = torch.tensor([0., 0., 1., 0.])
        result = detail_budget_pool(x, (8, 8))
        self.assertIn(0, result.source_indices[result.is_detail].tolist())

    def test_random_control_private_rng_and_repeatability(self):
        x = torch.ones(8*8, 4)
        before = torch.random.get_rng_state().clone()
        a = detail_budget_pool(x, (8, 8), policy='random', seed=3)
        b = detail_budget_pool(x, (8, 8), policy='random', seed=3)
        self.assertTrue(torch.equal(a.source_indices, b.source_indices))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_tied_features_stay_finite_and_receive_feature_gradients(self):
        x = torch.zeros(64, 4, requires_grad=True)
        a = detail_budget_pool(x, (8, 8))
        self.assertTrue(bool(torch.isfinite(a.tokens).all()))
        a.tokens.sum().backward()
        self.assertTrue(bool(torch.isfinite(x.grad).all()))
        self.assertGreater(float(x.grad.abs().sum()), 0)

    def test_source_equal_weight_and_teacher_detached(self):
        student = torch.tensor([5., 1., 3., 1., 1.], requires_grad=True)
        teacher = torch.zeros(5, requires_grad=True)
        # GroupA worst50%=5, groupB upper1.5 observations=(3+.5*1)/1.5.
        loss = source_balanced_tail_excess(student, teacher, ['A','A','B','B','B'],
                                         tail_fraction=.5)
        self.assertAlmostEqual(float(loss.detach()), (5+3.5/1.5)/2, places=6)
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertIsNotNone(student.grad)

    def test_single_question_group_is_not_silently_called_tail_risk(self):
        with self.assertRaisesRegex(ValueError, 'Single-question'):
            source_balanced_tail_excess(torch.ones(2), torch.zeros(2), ['A','B'])

    def test_ceil_free_fractional_tail_and_zero_when_student_is_better(self):
        values = torch.tensor([2., 1., 0.])
        loss = source_balanced_tail_excess(values, torch.zeros(3), ['A']*3, tail_fraction=.5)
        self.assertAlmostEqual(float(loss), 2.5/1.5, places=6)
        self.assertEqual(float(source_balanced_tail_excess(torch.zeros(3), torch.ones(3),
                                                         ['A']*3)), 0.)

    def test_invalid_policy_and_nonfinite_inputs(self):
        with self.assertRaises(ValueError):
            detail_budget_pool(torch.ones(64, 4), (8, 8), policy='oracle')
        with self.assertRaises(ValueError):
            detail_budget_pool(torch.full((64, 4), float('nan')), (8, 8))


if __name__ == '__main__':
    unittest.main()
