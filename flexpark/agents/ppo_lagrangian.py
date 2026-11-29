"""Stable-Baselines3 PPO with a learned penalty for departure-energy shortfall."""

import math

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, ConvertCallback


class PPOLagrangian(PPO):
    """Train on profit minus a learned charge per kWh of unmet guarantees.

    Pass the raw FlexParkEnv, which returns profit before the shortfall penalty
    and exposes shortfall in info["cost"]. The budget is in kWh per episode.
    All other options are forwarded to Stable-Baselines3 PPO.
    """

    def __init__(
        self,
        policy,
        env,
        *,
        cost_limit: float = 0.0,
        dual_learning_rate: float = 0.05,
        initial_multiplier: float = 1.0,
        **ppo_kwargs,
    ):
        for name, value in (
            ("cost_limit", cost_limit),
            ("dual_learning_rate", dual_learning_rate),
            ("initial_multiplier", initial_multiplier),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if dual_learning_rate == 0:
            raise ValueError("dual_learning_rate must be positive")

        self.cost_limit = float(cost_limit)
        self.dual_learning_rate = float(dual_learning_rate)
        self.lagrange_multiplier = float(initial_multiplier)
        super().__init__(policy, env, **ppo_kwargs)

    def _init_callback(self, callback, progress_bar=False):
        callbacks = [_LagrangianRollout()]
        if isinstance(callback, list):
            callbacks.extend(callback)
        elif isinstance(callback, BaseCallback):
            callbacks.append(callback)
        elif callback is not None:
            callbacks.append(ConvertCallback(callback))
        return super()._init_callback(CallbackList(callbacks), progress_bar)


class _LagrangianRollout(BaseCallback):
    model: PPOLagrangian

    def _on_training_start(self) -> None:
        self.episode_costs = np.zeros(self.training_env.num_envs, dtype=np.float64)
        # A continued learn() can begin in the middle of an episode.
        self.has_full_episode = self.model._last_episode_starts.copy()

    def _on_rollout_start(self) -> None:
        self.completed_costs: list[float] = []

    def _on_step(self) -> bool:
        costs = np.asarray([info["cost"] for info in self.locals["infos"]], dtype=float)
        if np.any(~np.isfinite(costs)) or np.any(costs < 0):
            raise ValueError("info['cost'] must be finite and nonnegative")

        # SB3 reads this array into the rollout buffer after on_step().
        self.locals["rewards"][:] -= self.model.lagrange_multiplier * costs
        self.episode_costs += costs
        done = self.locals["dones"]
        self.completed_costs.extend(self.episode_costs[done & self.has_full_episode])
        self.episode_costs[done] = 0.0
        self.has_full_episode[done] = True
        return True

    def _on_rollout_end(self) -> None:
        # A full episode may span multiple PPO rollouts.
        if self.completed_costs:
            mean_cost = float(np.mean(self.completed_costs))
            violation = mean_cost - self.model.cost_limit
            self.model.lagrange_multiplier = max(
                0.0, self.model.lagrange_multiplier + self.model.dual_learning_rate * violation
            )
            self.logger.record("lagrangian/episode_cost", mean_cost)
            self.logger.record("lagrangian/cost_violation", violation)
        self.logger.record("lagrangian/multiplier", self.model.lagrange_multiplier)
