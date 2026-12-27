import unittest

import torch

from tapo.core_tapo import (
    compute_tapo_loss,
    local_traj_valid_counts,
    trajectory_advantages,
    trajectory_loss_weights,
    weighted_row_loss,
)


class TAPOTests(unittest.TestCase):
    def test_trajectory_weighting_and_reordering(self):
        # A long failed trajectory must count once, just like a short success.
        result = trajectory_advantages(['q'] * 4, ['a', 'b', 'a', 'a'], [0, 1, 0, 0])
        torch.testing.assert_close(result, torch.tensor([-1., 1., -1., -1.]))

    def test_homogeneous_and_singleton(self):
        result = trajectory_advantages(['q', 'q', 'r'], ['a', 'b', 'c'], [1, 1, 0])
        torch.testing.assert_close(result, torch.zeros(3))

    def test_invalid_labels(self):
        with self.assertRaises(ValueError):
            trajectory_advantages(['q'], ['a'], [.5])
        with self.assertRaises(ValueError):
            trajectory_advantages(['q', 'q'], ['a', 'a'], [0, 1])

    def test_clipping_and_sign(self):
        # Positive ratio > 1.2 clips; negative ratio > 1.2 remains penalized.
        logp = torch.tensor([[.4, .4]], requires_grad=True)
        loss, _ = compute_tapo_loss(logp, torch.zeros_like(logp),
                                   torch.tensor([[1., -1.]]), torch.ones_like(logp),
                                   torch.ones_like(logp))
        loss.backward()
        self.assertEqual(logp.grad[0, 0].item(), 0)
        self.assertGreater(logp.grad[0, 1].item(), 0)

    def test_standard_clip_does_not_dual_clip_negative_ratio(self):
        # Official TAPO uses min(surr1, surr2) only. A large negative-advantage
        # ratio keeps growing instead of being held at clip_ratio_c * A.
        logp = torch.tensor([[1.5]], requires_grad=True)
        loss, stats = compute_tapo_loss(
            logp, torch.zeros_like(logp), torch.tensor([[-1.]]),
            torch.ones_like(logp), torch.ones_like(logp),
        )
        self.assertGreater(loss.item(), 3.0)
        self.assertEqual(stats["actor/pg_clipfrac_lower"], 0.0)
        loss.backward()
        self.assertGreater(logp.grad.abs().sum().item(), 0)

    def test_entropy_padding_and_empty_backward(self):
        logp = torch.zeros((2, 3), requires_grad=True)
        mask = torch.tensor([[1, 1, 0], [0, 0, 0]])
        entropy = torch.tensor([[.01, .02, 10.], [10., 10., 10.]])
        loss, stats = compute_tapo_loss(logp, logp.detach(), torch.ones_like(logp),
                                        mask, entropy)
        loss.backward()
        self.assertEqual(stats['actor/tapo_selected_fraction'], .5)
        self.assertEqual(logp.grad[0, 0].item(), 0)
        self.assertLess(logp.grad[0, 1].item(), 0)
        self.assertEqual(logp.grad[0, 2].item(), 0)
        logp.grad.zero_()
        zero, _ = compute_tapo_loss(logp, logp.detach(), torch.ones_like(logp),
                                   mask, torch.zeros_like(logp))
        zero.backward()
        self.assertEqual(zero.item(), 0)
        self.assertEqual(logp.grad.abs().sum().item(), 0)

    def test_mean_of_valid_sample_means(self):
        logp = torch.zeros((3, 2), requires_grad=True)
        advantage = torch.tensor([[1., 1.], [-1., -1.], [5., 5.]])
        mask = torch.tensor([[1, 0], [1, 1], [0, 0]])
        loss, _ = compute_tapo_loss(logp, logp.detach(), advantage, mask,
                                   torch.ones_like(logp))
        self.assertAlmostEqual(loss.item(), 0)

    def test_trajectory_aggregation_downweights_long_trajectories(self):
        traj_uids = ['long', 'long', 'long', 'short']
        valid = torch.tensor([True, True, True, True])
        counts = local_traj_valid_counts(traj_uids, valid)
        weights = trajectory_loss_weights(traj_uids, valid, counts, valid.device, torch.float32)
        row_loss = torch.tensor([0., 0., 0., 3.])
        # 行平均是 0.75；轨迹等权后长轨迹和短轨迹各占一半，损失为 1.5。
        self.assertAlmostEqual(weighted_row_loss(row_loss, weights).item(), 1.5)
        torch.testing.assert_close(weights, torch.tensor([1 / 6, 1 / 6, 1 / 6, 1 / 2]))


if __name__ == '__main__':
    unittest.main()
