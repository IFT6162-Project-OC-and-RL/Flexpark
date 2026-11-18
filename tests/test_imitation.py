import math
import unittest

import numpy as np
import torch

from flexpark.agents.imitation import collect_demonstrations, warm_start
from flexpark.agents.networks import DispatchActorCritic


class TeacherEnv:
    def __init__(self, idle=False):
        self.idle = idle
        self.seeds = []
        self.requests = []

    def reset(self, seed):
        self.seeds.append(seed)
        self.t = 0
        self.obs = np.array([0, seed], dtype=np.float32)
        self.mask = np.array([not self.idle, False])
        self.request = np.zeros(2, dtype=np.float32)
        return self.obs, self.mask

    def baseline_actions(self, allow_v2g):
        assert allow_v2g is False
        self.request[:] = [0.8, 0.9] if self.mask.any() else [0, 0]
        return self.request

    def imitation_action(self):
        raise AssertionError("direct behavior cloning must not use residual actions")

    def step(self, action):
        self.requests.append(action.copy())
        action.fill(0)  # Mutate the request and report a different applied action.
        reward = (float(self.obs[1]), -2.0, 3.0)[self.t]
        self.t += 1
        self.obs[0] = self.t
        if self.t == 2:
            self.mask[:] = False
        if self.t == 3:
            return None, None, reward, True, {"actions": action}
        return self.obs, self.mask, reward, False, {"actions": action}


class ImitationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.model = DispatchActorCritic(2, 2, hidden_size=8)

    def test_collect_teacher_requests_and_episode_returns(self):
        env = TeacherEnv()
        demos = collect_demonstrations(env, iter([1, 2]))

        self.assertEqual(env.seeds, [1, 2])
        self.assertEqual(demos.episodes, 2)
        torch.testing.assert_close(demos.observations, torch.tensor([
            [0., 1.], [1., 1.], [2., 1.], [0., 2.], [1., 2.], [2., 2.],
        ]))
        torch.testing.assert_close(demos.masks, torch.tensor([
            [True, False], [True, False], [False, False],
        ] * 2))
        torch.testing.assert_close(demos.actions, torch.from_numpy(np.stack(env.requests)))
        torch.testing.assert_close(demos.actions[:, 0], torch.tensor([0.8, 0.8, 0.] * 2))
        torch.testing.assert_close(demos.returns, torch.tensor([2., 1., 3., 3., 1., 3.]))

    def test_warm_start_improves_deterministic_actor_and_critic(self):
        demos = collect_demonstrations(TeacherEnv(), [1, 2])

        @torch.no_grad()
        def errors():
            actions, _, values = self.model.act(demos.observations, demos.masks, deterministic=True)
            return ((actions - demos.actions)[demos.masks].square().mean().item(),
                    (values - demos.returns).square().mean().item())

        initial_actor, initial_critic = errors()
        log_std = self.model.log_std.detach().clone()
        inactive_bias = self.model.actor[-1].bias[1].item()
        metrics = warm_start(TeacherEnv(), self.model, [1, 2], epochs=60,
                             learning_rate=0.02, minibatch_size=4)
        final_actor, final_critic = errors()

        self.assertEqual(metrics["samples"], 6)
        self.assertEqual(metrics["episodes"], 2)
        self.assertTrue(all(math.isfinite(value) for value in metrics.values()))
        self.assertLess(final_actor, initial_actor * 0.1)
        self.assertLess(final_critic, initial_critic * 0.3)
        self.assertEqual(self.model.actor[-1].bias[1].item(), inactive_bias)
        torch.testing.assert_close(self.model.log_std, log_std, rtol=0, atol=0)

    def test_idle_batch_updates_only_critic(self):
        before = [p.detach().clone() for p in self.model.actor.parameters()]
        obs = torch.tensor([0., 1.])
        value_before = self.model.value(obs).item()
        metrics = warm_start(TeacherEnv(idle=True), self.model, [1], minibatch_size=2)

        self.assertEqual(metrics["actor_loss"], 0.0)
        for old, new in zip(before, self.model.actor.parameters()):
            torch.testing.assert_close(old, new, rtol=0, atol=0)
        self.assertLess(abs(self.model.value(obs).item() - 2.), abs(value_before - 2.))

    def test_empty_seeds_rejected(self):
        with self.assertRaisesRegex(ValueError, "seed"):
            collect_demonstrations(TeacherEnv(), [])


if __name__ == "__main__":
    unittest.main()
