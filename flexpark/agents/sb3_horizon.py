"""Adapte un modèle PPO à l'interface act(env) avec observation de l'horizon de prix."""

from __future__ import annotations

from flexpark.envir.observation_horizon import build_observation_horizon


class SB3HorizonPolicy:

    def __init__(self, model, name: str = "PPO-horizon"):
        self.model, self.name = model, name

    def act(self, env):
        action, _ = self.model.predict(build_observation_horizon(env), deterministic=True)
        return action
