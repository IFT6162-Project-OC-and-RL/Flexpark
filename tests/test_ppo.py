import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from flexpark.agents.networks import ActorCritic, masked_bernoulli_stats
from flexpark.agents.ppo import RolloutCollector, clipped_policy_loss, compute_gae, ppo_update
from scripts import evaluate, train


class TinyEnv:
    def __init__(self, config_path=None):
        self.obs = np.zeros(2, dtype=np.float32)
        self.mask = np.zeros(3, dtype=bool)

    def reset(self, seed):
        self.t = 0
        self.seed = seed
        self.obs[:] = [0, seed % 7]
        self.mask[:] = [True, False, True]
        return self.obs, self.mask

    def profitable_offers(self):
        return np.array([1, 0, 0])

    def step(self, offers):
        assert self.t < 2 and offers.shape == self.mask.shape
        assert np.isin(offers, [0, 1]).all() and not offers[~self.mask].any()
        reward = float(self.seed + 2 * offers[0] - offers[2])
        self.t += 1
        self.obs[0] = self.t
        self.mask[:] = False
        if self.t == 2:
            return None, None, reward, True, {"metric": np.int64(42)}
        return self.obs, self.mask, reward, False, {}


class PPOTests(unittest.TestCase):
    def test_masked_joint_probability_entropy_and_gradients(self):
        logits = torch.tensor([[0.0, float("nan"), math.log(3)], [1., 2., 3.]], requires_grad=True)
        actions = torch.tensor([[True, True, False], [True, True, True]])
        mask = torch.tensor([[True, False, True], [False, False, False]])
        log_prob, entropy = masked_bernoulli_stats(logits, actions, mask)
        torch.testing.assert_close(log_prob, torch.tensor([math.log(0.5 * 0.25), 0.]))
        expected_entropy = math.log(2) - 0.75 * math.log(0.75) - 0.25 * math.log(0.25)
        torch.testing.assert_close(entropy, torch.tensor([expected_entropy, 0.]))
        (log_prob + entropy).sum().backward()
        torch.testing.assert_close(logits.grad[~mask], torch.zeros(4))

    def test_gae_stops_at_terminal_and_bootstraps_cutoff(self):
        rewards = torch.tensor([1., 2., 3., 4.])
        values = torch.tensor([.5, 1., 2., 1.])
        dones = torch.tensor([False, True, False, False])
        advantages, returns = compute_gae(rewards, values, dones, torch.tensor(3.), gae_lambda=.5)
        torch.testing.assert_close(advantages, torch.tensor([2., 1., 5., 6.]))
        torch.testing.assert_close(returns, torch.tensor([2.5, 2., 7., 7.]))
        _, terminal_returns = compute_gae(rewards, values, torch.ones_like(dones), torch.tensor(99.))
        torch.testing.assert_close(terminal_returns, rewards)

    def test_clipping_for_both_advantage_signs(self):
        ratios = torch.tensor([1.5, .5, 1.5, .5])
        advantages = torch.tensor([1., -1., -1., 1.])
        loss = clipped_policy_loss(ratios.log(), torch.zeros(4), advantages, .2)
        self.assertAlmostEqual(loss.item(), -(1.2 - .8 - 1.5 + .5) / 4)

    def test_collection_and_empty_mask_critic_update(self):
        model = ActorCritic(2, 3, 8)
        with torch.no_grad():
            for parameter in model.critic.parameters():
                parameter.zero_()
            model.critic[-1].bias.fill_(3.)
        optimizer = torch.optim.Adam(model.parameters())
        collector = RolloutCollector(TinyEnv(), [10, 11])
        first = collector.collect(model, 1)
        self.assertEqual(first.observations[0, 0].item(), 0.)
        self.assertEqual(first.masks[0].tolist(), [True, False, True])
        self.assertFalse(first.actions[~first.masks].any())
        log_probs, _ = masked_bernoulli_stats(model.actor(first.observations), first.actions, first.masks)
        torch.testing.assert_close(first.old_log_probs, log_probs)
        self.assertFalse(first.old_log_probs.requires_grad)
        reward = 10 + 2 * first.actions[0, 0].item() - first.actions[0, 2].item()
        self.assertEqual(first.returns.item(), reward + 3)
        ppo_update(model, optimizer, first, epochs=1)

        second = collector.collect(model, 1)
        self.assertEqual(collector.used_seeds, [10])
        self.assertEqual(collector.episode_returns, [reward + 10])
        self.assertEqual(second.returns.item(), 10.)
        self.assertFalse(second.actions.any())
        self.assertEqual(second.old_log_probs.item(), 0.)
        actor_before = [p.detach().clone() for p in model.actor.parameters()]
        critic_before = model.value(second.observations).item()
        metrics = ppo_update(model, optimizer, second, epochs=1)
        self.assertEqual(metrics["policy_loss"], 0.)
        self.assertEqual(metrics["entropy"], 0.)
        for before, after in zip(actor_before, model.actor.parameters()):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
        self.assertNotEqual(critic_before, model.value(second.observations).item())
        collector.collect(model, 1)
        self.assertEqual(collector.used_seeds, [10, 11])

    def test_cli_checkpoint_and_paired_evaluation(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), patch(
            "flexpark.envir.flexpark_env.FlexParkEnv", TinyEnv, create=True,
        ):
            root = Path(folder)
            checkpoint = str(root / "ppo.pt")
            train.main(["--policy", "offers", "--checkpoint", checkpoint, "--seed", "10", "--total-steps", "3",
                        "--rollout-steps", "2", "--epochs", "1"])
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                evaluate.main(["--checkpoint", checkpoint, "--seed-start", "11", "--episodes", "1"])
            evaluate.main(["--checkpoint", checkpoint, "--seed-start", "20", "--episodes", "3",
                           "--output-dir", folder, "--bootstrap-samples", "100"])
            summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["seeds"], [20, 21, 22])
            self.assertEqual(summary["policies"]["no_offers"]["mean_return"], 42.)
            self.assertEqual(summary["policies"]["all_eligible"]["mean_return"], 43.)
            self.assertEqual(summary["policies"]["positive_incremental"]["mean_return"], 44.)
            ppo_mean = summary["policies"]["ppo"]["mean_return"]
            self.assertAlmostEqual(summary["ppo_minus_baseline"]["no_offers"]["mean_return_difference"],
                                   ppo_mean - 42.)
            ci = summary["ppo_minus_baseline"]["no_offers"]["ci95"]
            self.assertGreaterEqual(ci[0], -1.)
            self.assertLessEqual(ci[1], 2.)
            records = [json.loads(line) for line in
                       (root / "trajectories.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(records), 24)
            self.assertEqual(records[0]["mask"], [True, False, True])
            self.assertEqual(records[-1]["info"]["metric"], 42)
            self.assertTrue(records[-1]["done"])


if __name__ == "__main__":
    unittest.main()
