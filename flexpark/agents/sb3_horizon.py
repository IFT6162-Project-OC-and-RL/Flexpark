"""Adaptateur : un modèle PPO entraîné sur FlexParkEnvHorizon, vu comme une politique `act(env)`.

Comme SB3Policy (scripts/train.py), mais il construit l'observation avec
horizon de prix. Il fonctionne avec n'importe quel FlexParkEnv : on peut donc
l'évaluer exactement comme les heuristiques, sur les mêmes journées.
"""

from __future__ import annotations

from flexpark.envir.observation_horizon import build_observation_horizon


class SB3HorizonPolicy:

    def __init__(self, model, name: str = "PPO-horizon"):
        self.model, self.name = model, name

    def act(self, env):
        action, _ = self.model.predict(build_observation_horizon(env), deterministic=True)
        return action
