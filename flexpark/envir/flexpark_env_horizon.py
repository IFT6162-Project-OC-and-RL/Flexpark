"""Étend FlexParkEnv avec une observation de l'horizon de prix.
La physique, les contrats et la récompense restent inchangés."""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from flexpark.envir.flexpark_env import FlexParkEnv
from flexpark.envir.observation_horizon import build_observation_horizon, observation_size


class FlexParkEnvHorizon(FlexParkEnv):

    def __init__(self, config_path: str, drivers_path: str, reveal_true_departure: bool = False):
        super().__init__(config_path, drivers_path, reveal_true_departure)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(observation_size(self.n_ports),),
                                                dtype=np.float32)

    def reset(self, seed=None, options=None):
        _, info = super().reset(seed=seed, options=options)
        return build_observation_horizon(self), info

    def step(self, action):
        _, reward, terminated, truncated, info = super().step(action)
        return (np.zeros(self.observation_space.shape, dtype=np.float32) if terminated or truncated
                else build_observation_horizon(self)), reward, terminated, truncated, info
