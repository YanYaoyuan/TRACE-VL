"""CPU checks of the new rank directions and initial adapter function."""
import unittest
import torch
from trace_vl.core_vlm.protected_state_migration import expand_pair, install_pair_forwards


class MigrationContract(unittest.TestCase):
    def test_delta_is_preserved_without_dead_new_directions(self):
        torch.manual_seed(17)
        a, b = torch.randn(8, 7), torch.randn(5, 8)
        na = torch.nn.Parameter(torch.randn(32, 7))
        nb = torch.nn.Parameter(torch.zeros(5, 32))
        expand_pair(a, b, na, nb)
        self.assertTrue(torch.equal(na[:8], a))
        self.assertTrue(torch.equal(nb[:, :8], b))
        self.assertTrue(torch.allclose(nb @ na, b @ a, atol=1e-6, rtol=1e-6))
        x = torch.randn(7)
        (nb @ na @ x).square().mean().backward()
        self.assertGreater(float(nb.grad[:, 8:].abs().sum()), 0.)
        self.assertEqual(int(torch.count_nonzero(nb[:, 8:])), 0)
        la, lb = torch.nn.Linear(7, 32, bias=False), torch.nn.Linear(32, 5, bias=False)
        with torch.no_grad():
            la.weight.copy_(na)
            lb.weight.copy_(nb)
        install_pair_forwards(la, lb)
        self.assertTrue(torch.equal(lb(la(x)), torch.nn.functional.linear(
            torch.nn.functional.linear(x, a), b)))
        lb(la(x)).square().mean().backward()
        self.assertGreater(float(lb.weight.grad[:, 8:].abs().sum()), 0.)

    def test_bad_old_rank_or_new_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            expand_pair(torch.randn(7, 4), torch.randn(3, 7),
                        torch.randn(32, 4), torch.zeros(3, 32))
        with self.assertRaises(ValueError):
            expand_pair(torch.randn(8, 4), torch.randn(3, 8),
                        torch.zeros(32, 4), torch.zeros(3, 32))


if __name__ == "__main__":
    unittest.main()
