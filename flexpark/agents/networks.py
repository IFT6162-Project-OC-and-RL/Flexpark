"""Masked per-port policies with scalar value critics."""

from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F


def masked_bernoulli_stats(logits, actions, mask):
    """Joint log probability and entropy summed over eligible ports only."""
    logits = logits.masked_fill(~mask, 0.0)
    signed_logits = torch.where(actions.bool(), logits, -logits)
    log_prob = -F.softplus(-signed_logits)
    entropy = logits.sigmoid() * F.softplus(-logits)
    entropy = entropy + (-logits).sigmoid() * F.softplus(logits)
    return (
        log_prob.masked_fill(~mask, 0.0).sum(dim=-1),
        entropy.masked_fill(~mask, 0.0).sum(dim=-1),
    )


class _ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_ports, hidden_size=64):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_ports = n_ports
        self.hidden_size = hidden_size

        def mlp(output_size):
            return nn.Sequential(
                nn.Linear(obs_dim, hidden_size), nn.Tanh(),
                nn.Linear(hidden_size, hidden_size), nn.Tanh(),
                nn.Linear(hidden_size, output_size),
            )

        self.actor = mlp(n_ports)
        self.critic = mlp(1)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


class ActorCritic(_ActorCritic):
    """Bernoulli policy for the contract-offer pilot."""

    policy_type = "bernoulli"

    @torch.no_grad()
    def act(self, obs, mask, deterministic=False):
        """Return binary offers, their joint log probability, and V(obs)."""
        logits = self.actor(obs)
        if deterministic:
            actions = logits > 0
        else:
            probs = logits.masked_fill(~mask, 0.0).sigmoid()
            actions = torch.rand_like(probs) < probs
        actions = actions & mask
        log_prob, _ = masked_bernoulli_stats(logits, actions, mask)
        return actions, log_prob, self.value(obs)

    def rollout_action(self, obs, mask):
        return (*self.act(obs, mask), None)

    def evaluate_samples(self, obs, mask, samples):
        return masked_bernoulli_stats(self.actor(obs), samples, mask)


def _tanh_log_det(latent):
    # log(1 - tanh(z)^2), without rounding tanh(z) to +/-1.
    magnitude = latent.abs()
    return 2 * (math.log(2) - magnitude - F.softplus(-2 * magnitude))


def _squashed_log_prob(normal, latent, mask):
    log_prob = normal.log_prob(latent) - _tanh_log_det(latent)
    return log_prob.masked_fill(~mask, 0.0).sum(dim=-1)


class DispatchActorCritic(_ActorCritic):
    """Tanh-squashed diagonal Gaussian for normalized dispatch proposals."""

    policy_type = "dispatch"

    def __init__(self, obs_dim, n_ports, hidden_size=64):
        super().__init__(obs_dim, n_ports, hidden_size)
        self.log_std = nn.Parameter(torch.full((n_ports,), -0.5))

    def _normal(self, obs, mask):
        mean = self.actor(obs).masked_fill(~mask, 0.0)
        log_std = self.log_std.expand_as(mean).masked_fill(~mask, 0.0).clamp(-5.0, 2.0)
        return torch.distributions.Normal(mean, log_std.exp())

    def act(self, obs, mask, deterministic=False):
        """Return normalized proposals, joint proposal log probability, and V(obs)."""
        return self.rollout_action(obs, mask, deterministic)[:3]

    @torch.no_grad()
    def rollout_action(self, obs, mask, deterministic=False):
        """Like act, with the pre-tanh latent appended for exact PPO scoring."""
        normal = self._normal(obs, mask)
        latent = (normal.mean if deterministic else normal.sample()).masked_fill(~mask, 0.0)
        return latent.tanh(), _squashed_log_prob(normal, latent, mask), self.value(obs), latent

    def evaluate_samples(self, obs, mask, samples):
        """Score fixed rollout latents and estimate current squashed-policy entropy."""
        normal = self._normal(obs, mask)
        latent = samples.detach().masked_fill(~mask, 0.0)
        log_prob = _squashed_log_prob(normal, latent, mask)
        # H(tanh(Z)) = H(Z) + E[log |d tanh(Z)/dZ|]. Use a fresh, pathwise sample.
        entropy_latent = normal.rsample().masked_fill(~mask, 0.0)
        entropy = normal.entropy() + _tanh_log_det(entropy_latent)
        return log_prob, entropy.masked_fill(~mask, 0.0).sum(dim=-1)


class ResidualActorCritic(DispatchActorCritic):
    """Learn deviations from a frozen, behavior-cloned actor in latent space."""

    policy_type = "residual_dispatch"

    def __init__(self, obs_dim, n_ports, hidden_size=64):
        super().__init__(obs_dim, n_ports, hidden_size)
        self.reference_actor = deepcopy(self.actor).requires_grad_(False)

    def pin_reference(self):
        self.reference_actor.load_state_dict(self.actor.state_dict())

    def _normal(self, obs, mask):
        mean = (self.actor(obs) - self.reference_actor(obs)).masked_fill(~mask, 0.0)
        log_std = self.log_std.expand_as(mean).masked_fill(~mask, 0.0).clamp(-5.0, 2.0)
        return torch.distributions.Normal(mean, log_std.exp())
