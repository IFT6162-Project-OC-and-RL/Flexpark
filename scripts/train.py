# Entraîne PPO sur le profit net et évalue le modèle sur des épisodes appariés.

import argparse
import json
import shutil
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from flexpark.experiment import provenance
from evaluate import run_episode                 # même fonction que pour les heuristiques
from flexpark.baselines.heuristics import AFAP, PriceAware
from flexpark.envir.flexpark_env import FlexParkEnv
from flexpark.envir.observation import build_observation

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
    parser.add_argument("--gamma", type=float, default=1.0, help="1.0 matches undiscounted episode profit")
    args = parser.parse_args()
    if args.timesteps <= 0 or args.eval_episodes <= 0 or not 0 < args.gamma <= 1:
        parser.error("Positive steps/episodes and gamma in (0, 1] required")


    out = ROOT / "results" / "models" / f"ppo_sb3_v2_{Path(args.config).stem}_{args.timesteps}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    train_env = Monitor(PenalizedReward(FlexParkEnv(args.config, args.drivers)), filename=str(out / "monitor"))
    model = PPO("MlpPolicy", train_env, n_steps=1120, batch_size=112, learning_rate=3e-4,
                gamma=args.gamma, seed=args.seed, verbose=1)
    metadata = provenance(args.config, args.drivers, train_env.unwrapped)
    start = time.time()
    model.learn(total_timesteps=args.timesteps)

    print(f"\nEntraînement : {model.num_timesteps} pas ({model.num_timesteps // train_env.unwrapped.simulation_length} épisodes) "
          f"en {time.time() - start:.0f} s")

    model.save(out / "model.zip")
    shutil.copy(args.config, out / Path(args.config).name)
    shutil.copy(args.drivers, out / "drivers.yaml")
    metadata.update(requested_timesteps=args.timesteps, actual_timesteps=model.num_timesteps,
                    seed=args.seed, gamma=args.gamma)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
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
        json.dump({"timesteps": model.num_timesteps, "requested_timesteps": args.timesteps, "seed": args.seed, "results": summary}, f, indent=1)


if __name__ == "__main__":
    main()
