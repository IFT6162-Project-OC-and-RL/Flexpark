#python scripts/train.py --timesteps 50000

import argparse
import json
import shutil
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from evaluate import run_episode                 # même fonction que pour les heuristiques
from flexpark.baselines.heuristics import AFAP, PriceAware
from flexpark.envir.flexpark_env import FlexParkEnv
from flexpark.envir.observation import build_observation
from flexpark.agents.ppo_lagrangian import PPOLagrangian

ROOT = Path(__file__).resolve().parents[1]


class PenalizedReward(gym.Wrapper):
    # donne à PPO la récompense r_t − λ·U_t (la pénalité devient partie de la récompense)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward - self.env.unwrapped.penalty * info["cost"], terminated, truncated, info


class SB3Policy:

    def __init__(self, model, name="PPO (SB3)"):
        self.model, self.name = model, name

    def act(self, env):
        action, _ = self.model.predict(build_observation(env), deterministic=True)
        return action


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=ROOT / "configs" / "workplace_10.yaml")
    parser.add_argument("--drivers", default=ROOT / "configs" / "drivers.yaml")
    parser.add_argument("--timesteps", type=int, default=50_000)   # 112 pas par journée
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()


    #out = ROOT / "results" / "models" / f"ppo_sb3_{Path(args.config).stem}_{args.timesteps}_seed{args.seed}"
    out = ROOT / "results" / "models" / f"ppo_lagrangian_{Path(args.config).stem}_{args.timesteps}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    #train_env = Monitor(PenalizedReward(FlexParkEnv(args.config, args.drivers)), filename=str(out / "monitor"))
    train_env = Monitor(FlexParkEnv(args.config, args.drivers),filename=str(out / "monitor"))
    #model = PPO("MlpPolicy", train_env, n_steps=1120, batch_size=112, learning_rate=3e-4,
    #            gamma=0.99, seed=args.seed, verbose=1)
    model = PPOLagrangian(
        "MlpPolicy",
        train_env,
        cost_limit=1.0,
        dual_learning_rate=0.05,
        initial_multiplier=1.0,
        n_steps=1120,
        batch_size=112,
        learning_rate=3e-4,
        gamma=0.99,
        seed=args.seed,
        verbose=1,
    )
    start = time.time()
    model.learn(total_timesteps=args.timesteps)

    print(f"\nEntraînement : {model.num_timesteps} pas ({model.num_timesteps // 112} journees) "
          f"en {time.time() - start:.0f} s")

    model.save(out / "model.zip")
    shutil.copy(args.config, out / Path(args.config).name)
    shutil.copy(args.drivers, out / "drivers.yaml")
    train_env.close()

    env = FlexParkEnv(args.config, args.drivers)
    policies = [AFAP("none"), PriceAware("none"), PriceAware("all"), SB3Policy(model)]
    summary = {}
    try:
        for policy in policies:
            runs = [run_episode(env, policy, s) for s in range(args.eval_episodes)]
            mean = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
            summary[policy.name] = mean
            print(f"{policy.name:28s} J = {mean['J']:7.2f} € | pénalité {mean['penalty']:5.2f} | "
                  f"offres {mean['offered']:4.1f}  acceptés {mean['accepted']:4.1f}/{mean['n_evs']:4.1f} | "
                  f"V2G {mean['v2g_kwh']:5.1f} kWh | surcharge max {mean['max_overload_kw']:.2f} kW")
    finally:
        env.close()

    with open(out / "evaluation.json", "w", encoding="utf-8") as f:
        json.dump({"timesteps": args.timesteps, "seed": args.seed, "results": summary}, f, indent=1)


if __name__ == "__main__":
    main()
