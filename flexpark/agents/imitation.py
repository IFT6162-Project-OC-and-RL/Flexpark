"""Behavior cloning of the charge-only teacher for direct dispatch policies."""

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch.nn import functional as F


@dataclass
class Demonstrations:
    observations: torch.Tensor
    masks: torch.Tensor
    actions: torch.Tensor
    returns: torch.Tensor
    episodes: int


def collect_demonstrations(env, seeds) -> Demonstrations:
    """Roll out one charge-only teacher episode per seed and return CPU tensors.

    Targets are the teacher's normalized dispatch requests, not the actions
    applied after safety projection. Use the direct dispatch environment here;
    residual action adaptation belongs to fine-tuning.
    """
    observations, masks, actions, returns = [], [], [], []
    episodes = 0
    for seed in seeds:
        obs, mask = env.reset(seed=seed)
        done = False
        rewards = []
        while not done:
            # The environment may reuse buffers or mutate the request in step().
            observations.append(np.array(obs, dtype=np.float32, copy=True))
            masks.append(np.array(mask, dtype=bool, copy=True))
            request = env.baseline_actions(False)
            actions.append(np.array(request, dtype=np.float32, copy=True))
            obs, mask, reward, done, _ = env.step(request)
            rewards.append(float(reward))

        episode_returns = [0.0] * len(rewards)
        remaining = 0.0
        for t in reversed(range(len(rewards))):
            remaining += rewards[t]
            episode_returns[t] = remaining
        returns.extend(episode_returns)
        episodes += 1

    if not episodes:
        raise ValueError("at least one demonstration seed is required")
    return Demonstrations(
        torch.from_numpy(np.stack(observations)),
        torch.from_numpy(np.stack(masks)),
        torch.from_numpy(np.stack(actions)),
        torch.tensor(returns, dtype=torch.float32),
        episodes,
    )


def warm_start(env, model, seeds, *, epochs=12, learning_rate=1e-3,
               minibatch_size=128) -> dict:
    """Fit a dispatch actor and critic in place; leave exploration scale unchanged.

    Return sample and episode counts plus mean training MSEs. Actor MSE is
    averaged over eligible port decisions; value MSE includes idle timesteps.
    """
    if epochs < 1 or minibatch_size < 1:
        raise ValueError("epochs and minibatch_size must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")

    demos = collect_demonstrations(env, seeds)
    param = next(model.parameters())
    obs = demos.observations.to(param)
    masks = demos.masks.to(device=param.device)
    actions = demos.actions.to(param)
    returns = demos.returns.to(param)
    # Scale the value loss, not the value targets used by PPO or the inputs.
    return_scale = returns.square().mean().clamp_min(1).sqrt()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    n = len(returns)
    actor_total = returns.new_zeros(())
    value_total = returns.new_zeros(())
    decision_count = 0
    for _ in range(epochs):
        order = torch.randperm(n, device=param.device)
        for batch in order.split(minibatch_size):
            value_error = model.value(obs[batch]) - returns[batch]
            loss = (value_error / return_scale).square().mean()
            value_total += value_error.detach().square().sum()

            mask = masks[batch]
            rows, ports = mask.nonzero(as_tuple=True)
            if rows.numel():
                proposals = model.actor(obs[batch]).tanh()
                actor_loss = F.mse_loss(proposals[rows, ports], actions[batch[rows], ports])
                loss = loss + actor_loss
                actor_total += actor_loss.detach() * rows.numel()
                decision_count += rows.numel()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    return {
        "samples": n,
        "episodes": demos.episodes,
        "actor_loss": actor_total.item() / max(decision_count, 1),
        "value_loss": value_total.item() / (epochs * n),
    }
