"""From-scratch PPO for FlexPark's per-port offer and dispatch policies."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch.nn import functional as F

from .networks import ActorCritic, DispatchActorCritic, ResidualActorCritic


def compute_gae(rewards, values, dones, last_value, gamma=1.0, gae_lambda=0.95):
    """Time-major GAE; last_value bootstraps only a nonterminal cutoff."""
    advantages = torch.empty_like(values)
    next_value = last_value
    trace = torch.zeros_like(values[0])
    for t in reversed(range(len(rewards))):
        delta = rewards[t] - values[t] + gamma * torch.where(dones[t], 0.0, next_value)
        trace = delta + gamma * gae_lambda * torch.where(dones[t], 0.0, trace)
        advantages[t] = trace
        next_value = values[t]
    return advantages, advantages + values


def clipped_policy_loss(log_prob, old_log_prob, advantages, clip_coef):
    ratio = (log_prob - old_log_prob).exp()
    clipped = ratio.clamp(1.0 - clip_coef, 1.0 + clip_coef)
    return -torch.minimum(ratio * advantages, clipped * advantages).mean()


@dataclass
class Rollout:
    observations: torch.Tensor
    masks: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    latents: Optional[torch.Tensor] = None  # Pre-tanh dispatch samples; absent for offers.


class RolloutCollector:
    """Carry unfinished episodes across updates; reset only after termination."""

    def __init__(self, env, seeds):
        self.env = env
        self.seeds = iter(seeds)
        self.used_seeds = []
        self.episode_returns = []
        self._reset()

    def _reset(self):
        seed = next(self.seeds)
        self.obs, self.mask = self.env.reset(seed=seed)
        self.used_seeds.append(seed)
        self.done = False
        self.episode_return = 0.0

    @torch.no_grad()
    def collect(self, model, steps, gamma=1.0, gae_lambda=0.95):
        if steps < 1:
            raise ValueError("rollout must contain at least one step")
        device = next(model.parameters()).device
        observations, masks, actions, log_probs, values, rewards, dones = (
            [], [], [], [], [], [], []
        )
        latents = []
        for _ in range(steps):
            if self.done:
                self._reset()
            # Copy in case the environment reuses its observation buffers.
            obs = torch.tensor(self.obs, dtype=torch.float32, device=device)
            mask = torch.tensor(self.mask, dtype=torch.bool, device=device)
            action, log_prob, value, latent = model.rollout_action(obs, mask)
            observations.append(obs)
            masks.append(mask)
            actions.append(action)
            log_probs.append(log_prob)
            values.append(value)
            if latent is not None:
                latents.append(latent)
            # Preserve the pilot's integer offers and isolate proposals from env mutation.
            dtype = np.int8 if action.dtype == torch.bool else np.float32
            self.obs, self.mask, reward, self.done, _ = self.env.step(
                action.cpu().numpy().astype(dtype)
            )
            rewards.append(float(reward))
            dones.append(bool(self.done))
            self.episode_return += rewards[-1]
            if self.done:
                self.episode_returns.append(self.episode_return)

        last_value = torch.zeros_like(values[-1])
        if not self.done:
            last_obs = torch.as_tensor(self.obs, dtype=torch.float32, device=device)
            last_value = model.value(last_obs)
        advantages, returns = compute_gae(
            torch.tensor(rewards, dtype=torch.float32, device=device),
            torch.stack(values), torch.tensor(dones, dtype=torch.bool, device=device),
            last_value, gamma, gae_lambda,
        )
        return Rollout(
            torch.stack(observations), torch.stack(masks), torch.stack(actions),
            torch.stack(log_probs), advantages, returns,
            latents=torch.stack(latents) if latents else None,
        )


def ppo_update(model, optimizer, rollout, epochs=4, minibatch_size=64,
               clip_coef=0.2, value_coef=0.5, entropy_coef=0.01, max_grad_norm=0.5):
    """Optimize one fresh rollout for several shuffled minibatch passes."""
    decisions = rollout.masks.any(dim=-1)
    samples = rollout.actions if rollout.latents is None else rollout.latents
    advantages = rollout.advantages.clone()
    active_adv = advantages[decisions]
    if active_adv.numel() > 1:
        advantages[decisions] = (active_adv - active_adv.mean()) / (
            active_adv.std(unbiased=False) + 1e-8
        )

    n = len(advantages)
    totals = torch.zeros(3, device=advantages.device)
    decision_count = 0
    for _ in range(epochs):
        order = torch.randperm(n, device=advantages.device)
        for batch in order.split(minibatch_size):
            value_loss = F.mse_loss(model.value(rollout.observations[batch]), rollout.returns[batch])
            loss = value_coef * value_loss
            actor_batch = batch[decisions[batch]]
            n_active = actor_batch.numel()
            if n_active:
                log_prob, entropy = model.evaluate_samples(
                    rollout.observations[actor_batch], rollout.masks[actor_batch], samples[actor_batch],
                )
                policy_loss = clipped_policy_loss(
                    log_prob, rollout.old_log_probs[actor_batch], advantages[actor_batch], clip_coef,
                )
                entropy = entropy.mean()
                loss = loss + policy_loss - entropy_coef * entropy
                totals[0] += policy_loss.detach() * n_active
                totals[2] += entropy.detach() * n_active
                decision_count += n_active
            totals[1] += value_loss.detach() * batch.numel()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

    policy_loss, value_loss, entropy = totals.tolist()
    return {
        "policy_loss": policy_loss / max(decision_count, 1),
        "value_loss": value_loss / (epochs * n),
        "entropy": entropy / max(decision_count, 1),
    }


def save_checkpoint(path, model, train_seeds):
    torch.save({
        "policy_type": model.policy_type,
        "obs_dim": model.obs_dim,
        "n_ports": model.n_ports,
        "hidden_size": model.hidden_size,
        "model_state": model.state_dict(),
        "train_seeds": list(train_seeds),
    }, path)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    policy_type = checkpoint.get("policy_type", ActorCritic.policy_type)
    model_class = {
        ActorCritic.policy_type: ActorCritic,
        DispatchActorCritic.policy_type: DispatchActorCritic,
        ResidualActorCritic.policy_type: ResidualActorCritic,
    }.get(policy_type)
    if model_class is None:
        raise ValueError(f"Unknown PPO policy type: {policy_type!r}")
    model = model_class(checkpoint["obs_dim"], checkpoint["n_ports"], checkpoint["hidden_size"])
    model.load_state_dict(checkpoint["model_state"])
    return model.eval(), checkpoint["train_seeds"]
