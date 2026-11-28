"""FlexParkEnvHorizon : le même environnement, avec l'observation « horizon de prix ».

On HÉRITE de FlexParkEnv sans le modifier : la physique, les contrats, la
sécurité, la récompense et le coût sont strictement identiques. Seule
l'observation renvoyée par reset() et step() change (observation_horizon.py).
Les résultats restent donc directement comparables à ceux de FlexParkEnv.
"""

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
