"""Fitted soft Q-learning over a finite set of MPC settings."""

from itertools import product

import numpy as np
import torch
from torch import nn

from flexpark.baselines.mpc import ContractMPC
from flexpark.envir.observation import build_observation


# Each action chooses a planning buffer and an offer rule for the next hour.
SETTINGS = tuple(product((0, 1, 2, 3), ("none", "selective")))
FIXED_ACTION = SETTINGS.index((1, "selective"))
DECISION_STEPS = 4


def mpc_settings():
    return [ContractMPC(offers=offers, buffer_steps=buffer) for buffer, offers in SETTINGS]


def observation(env):
    """Use the declared departure times and prices available to MPC."""
    sim = env.ev2gym
    now = sim.current_step
    prices = -sim.charge_prices[0, now:]
    if not len(prices):
        prices = -sim.charge_prices[0, -1:]
    forecast = [prices[:horizon].mean() / env.base_price for horizon in (4, 8, 16, 32)]
    return np.concatenate((build_observation(env), forecast)).astype(np.float32)


def bellman_target(reward, next_q, terminal, temperature):
    """An undiscounted finite-day backup, with zero value after termination."""
    if temperature == 0:
        future = next_q.max(dim=-1).values
    else:
        # Center before division to stay stable even for small temperatures.
        highest = next_q.max(dim=-1).values
        future = highest + temperature * torch.logsumexp(
            (next_q - highest.unsqueeze(-1)) / temperature, dim=-1
        )
    return reward + future.masked_fill(terminal, 0.0)


class QNetwork(nn.Module):
    def __init__(self, n_features, width=256):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_features, width), nn.LayerNorm(width), nn.SiLU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(),
            nn.Linear(width, len(SETTINGS)),
        )
        # Start with equal action values and learn their differences from data.
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features):
        return self.layers(features)


class FittedQPolicy:
    """Execute the greedy policy for its learned action values."""

    def __init__(self, checkpoint):
        self.temperature = checkpoint["temperature"]
        self.name = f"Fitted Q (entropy {self.temperature:g})"
        self.mean = checkpoint["mean"].cpu()
        self.scale = checkpoint["scale"].cpu()
        self.net = QNetwork(len(self.mean), checkpoint["width"])
        self.net.load_state_dict(checkpoint["model"])
        self.net.eval()
        self.controllers = mpc_settings()
        self.index = FIXED_ACTION
        self.action_counts = [0] * len(SETTINGS)

    def act(self, env):
        if env.ev2gym.current_step % DECISION_STEPS == 0:
            features = torch.from_numpy(observation(env))
            if features.shape != self.mean.shape:
                raise ValueError("This fitted Q checkpoint does not match the site's observation size.")
            with torch.inference_mode():
                q = self.net((features - self.mean) / self.scale)
            self.index = int(q.argmax())
            self.action_counts[self.index] += 1
        return self.controllers[self.index].act(env)
