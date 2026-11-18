import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from flexpark.agents.networks import ActorCritic, DispatchActorCritic
from flexpark.agents.ppo import RolloutCollector, load_checkpoint, ppo_update, save_checkpoint


class ProjectingDispatchEnv:
    def reset(self, seed):
        self.t = 0
        self.obs = np.array([0, seed % 7], dtype=np.float32)
        self.mask = np.array([True, False, True])
        self.proposals = []
        return self.obs, self.mask

    def step(self, action):
        assert action.shape == self.mask.shape and action.dtype == np.float32
        assert np.all(np.abs(action) <= 1) and not action[~self.mask].any()
        self.proposals.append(action.copy())
        # Deliberately project in-place to exercise isolation of the stored proposal.
        action.fill(0)
        self.t += 1
        self.obs[0] = self.t
        if self.t == 2:
            self.mask[:] = False
        if self.t == 3:
            return None, None, float(self.t), True, {"actions": action}
        return self.obs, self.mask, float(self.t), False, {"actions": action}


class DispatchPPOTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.model = DispatchActorCritic(2, 3, 8)
        self.obs = torch.zeros(2)
        self.mask = torch.tensor([True, False, True])

    def test_stochastic_and_deterministic_proposals(self):
        obs = self.obs.expand(128, -1)
        mask = self.mask.expand(128, -1)
        with torch.no_grad():
            mean = self.model.actor(self.obs)
        deterministic, log_prob, value = self.model.act(self.obs, self.mask, deterministic=True)
        torch.testing.assert_close(deterministic, mean.tanh().masked_fill(~self.mask, 0))
        self.assertEqual(log_prob.ndim, 0)
        self.assertEqual(value.ndim, 0)
        proposals, _, _ = self.model.act(obs, mask)
        self.assertTrue((proposals.abs() <= 1).all())
        self.assertFalse(proposals[~mask].any())
        self.assertTrue((proposals[:, self.mask].std(dim=0) > 0.1).all())

    def test_change_of_variables_and_fixed_sample_gradients(self):
        with torch.no_grad():
            for p in self.model.actor.parameters():
                p.zero_()
            self.model.actor[-1].bias.copy_(torch.tensor([0.2, 0.0, -0.3]))
            self.model.log_std.copy_(torch.tensor([-0.4, 0.0, 0.1]))
        latent = torch.tensor([0.7, float("nan"), -1.2], requires_grad=True)
        log_prob, _ = self.model.evaluate_samples(self.obs, self.mask, latent)
        z = latent.detach()[self.mask]
        mean = self.model.actor[-1].bias.detach()[self.mask]
        log_std = self.model.log_std.detach()[self.mask]
        inv_var = (-2 * log_std).exp()
        expected = -0.5 * (z - mean).square() * inv_var - log_std - 0.5 * math.log(2 * math.pi)
        torch.testing.assert_close(log_prob, (expected - torch.log1p(-z.tanh().square())).sum())
        log_prob.backward()
        mean_grad = torch.zeros(3)
        scale_grad = torch.zeros(3)
        mean_grad[self.mask] = (z - mean) * inv_var
        scale_grad[self.mask] = (z - mean).square() * inv_var - 1
        torch.testing.assert_close(self.model.actor[-1].bias.grad, mean_grad)
        torch.testing.assert_close(self.model.log_std.grad, scale_grad)
        self.assertIsNone(latent.grad)

    def test_saturation_and_entropy_gradients(self):
        with torch.no_grad():
            self.model.actor[-1].bias.copy_(torch.tensor([30.0, 0.0, -30.0]))
        proposal, old_log_prob, _, latent = self.model.rollout_action(
            self.obs, self.mask, deterministic=True,
        )
        torch.testing.assert_close(proposal, torch.tensor([1.0, 0.0, -1.0]))
        log_prob, entropy = self.model.evaluate_samples(self.obs, self.mask, latent)
        torch.testing.assert_close(log_prob, old_log_prob)
        self.assertTrue(torch.isfinite(log_prob))
        self.assertTrue(torch.isfinite(entropy))
        # In saturation the Jacobian is nearly linear, so entropy pulls each mean inward.
        entropy.backward()
        torch.testing.assert_close(self.model.actor[-1].bias.grad, torch.tensor([-2.0, 0.0, 2.0]))
        self.assertTrue(torch.isfinite(self.model.log_std.grad).all())
        self.assertEqual(self.model.log_std.grad[1].item(), 0.0)

    def test_rollout_and_update_use_unprojected_proposals(self):
        env = ProjectingDispatchEnv()
        collector = RolloutCollector(env, [5])
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01)
        rollout = collector.collect(self.model, 2)
        torch.testing.assert_close(rollout.actions, torch.from_numpy(np.stack(env.proposals)))
        torch.testing.assert_close(rollout.actions, rollout.latents.tanh())
        self.assertFalse(rollout.latents.requires_grad)
        self.assertFalse(rollout.old_log_probs.requires_grad)
        log_prob, _ = self.model.evaluate_samples(rollout.observations, rollout.masks, rollout.latents)
        torch.testing.assert_close((log_prob - rollout.old_log_probs).exp(), torch.ones(2))
        bias = self.model.actor[-1].bias.detach().clone()
        log_std = self.model.log_std.detach().clone()
        metrics = ppo_update(self.model, optimizer, rollout, epochs=1, entropy_coef=0)
        self.assertTrue(all(math.isfinite(x) for x in metrics.values()))
        # On the first minibatch, ratios are one and normalized advantages sum to zero.
        self.assertAlmostEqual(metrics["policy_loss"], 0.0, places=5)
        self.assertFalse(torch.equal(bias[self.mask], self.model.actor[-1].bias[self.mask]))
        self.assertFalse(torch.equal(log_std[self.mask], self.model.log_std[self.mask]))
        self.assertEqual(log_std[1].item(), self.model.log_std[1].item())

        idle = collector.collect(self.model, 1)
        self.assertFalse(idle.masks.any())
        self.assertFalse(idle.actions.any())
        self.assertEqual(idle.old_log_probs.item(), 0.0)
        self.assertEqual(idle.returns.item(), 3.0)
        _, entropy = self.model.evaluate_samples(idle.observations, idle.masks, idle.latents)
        self.assertEqual(entropy.item(), 0.0)
        policy_before = [p.detach().clone() for p in (*self.model.actor.parameters(), self.model.log_std)]
        critic_before = self.model.value(idle.observations).detach()
        metrics = ppo_update(self.model, optimizer, idle, epochs=1)
        self.assertEqual(metrics["policy_loss"], 0.0)
        self.assertEqual(metrics["entropy"], 0.0)
        for before, after in zip(policy_before, (*self.model.actor.parameters(), self.model.log_std)):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
        self.assertNotEqual(critic_before.item(), self.model.value(idle.observations).item())

    def test_checkpoint_dispatch_and_legacy_bernoulli(self):
        pilot = ActorCritic(2, 3, 8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "policy.pt"
            with torch.no_grad():
                self.model.log_std.fill_(0.2)
            save_checkpoint(path, self.model, [5, 7])
            restored, seeds = load_checkpoint(path)
            self.assertIs(type(restored), DispatchActorCritic)
            self.assertFalse(restored.training)
            self.assertEqual(seeds, [5, 7])
            torch.testing.assert_close(restored.state_dict(), self.model.state_dict())
            torch.testing.assert_close(
                restored.act(self.obs, self.mask, deterministic=True),
                self.model.act(self.obs, self.mask, deterministic=True),
            )
            torch.save({"obs_dim": 2, "n_ports": 3, "hidden_size": 8,
                        "model_state": pilot.state_dict(), "train_seeds": [10]}, path)
            restored, seeds = load_checkpoint(path)
            self.assertIs(type(restored), ActorCritic)
            self.assertEqual(seeds, [10])
            torch.testing.assert_close(restored.state_dict(), pilot.state_dict())


if __name__ == "__main__":
    unittest.main()
