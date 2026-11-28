"""Compare toutes les méthodes sur les mêmes journées : heuristiques, MPC, oracle, PPO.

Usage (env conda `flexpark`) :
    python scripts/evaluate_methods.py --config configs/public_10.yaml --episodes 30 \\
        --ppo results/models/ppo_sb3_public_10_700000_seed0 \\
        --ppo-horizon results/models/ppo_h_public_10_700000_seed0

Chaque méthode joue les journées de graines 0..n−1 (les mêmes que scripts/evaluate.py) :
mêmes VE, mêmes prix, mêmes conducteurs. On mesure, par journée, J et ses termes,
l'énergie manquante, le V2G, la surcharge et le TEMPS DE DÉCISION moyen par pas.

Méthodes : AFAP, PriceAware, MPC (départ annoncé), Oracle (avenir connu, offre « none »
seulement), PPO (observation de base) et PPO-horizon, si leurs dossiers sont donnés.

Sortie : results/methods_<config>_<offer>.json  →  lu par notebooks/analysis_methods.ipynb
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from evaluate import run_episode
from flexpark.experiment import provenance
from flexpark.baselines.heuristics import AFAP, PriceAware
from flexpark.baselines.mpc import MPC
from flexpark.baselines.oracle_milp import Oracle
from flexpark.envir.flexpark_env import FlexParkEnv

ROOT = Path(__file__).resolve().parents[1]


class Timed:
    """Mesure le temps de calcul de chaque décision d'une politique."""

    def __init__(self, policy):
        self.policy, self.name, self.seconds, self.calls = policy, policy.name, 0.0, 0

    def act(self, env):
        t0 = time.perf_counter()
        a = self.policy.act(env)
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        return a


def build_methods(args) -> list[tuple[str, object]]:
    if args.offer == "learned":
        methods = [(f"{name}/{offer}", cls(offer))
                   for offer in ("none", "all")
                   for name, cls in (("AFAP", AFAP), ("PriceAware", PriceAware))]
        methods += [(f"MPC/{offer}", MPC(offer, horizon=args.horizon, margin_steps=args.margin))
                    for offer in ("none", "all")]
    else:
        methods = [("AFAP", AFAP(args.offer)), ("PriceAware", PriceAware(args.offer)),
                   ("MPC", MPC(args.offer, horizon=args.horizon, margin_steps=args.margin))]
    if args.offer == "none":
        methods.append(("Oracle", Oracle("none")))
    if args.ppo or args.ppo_horizon:
        from stable_baselines3 import PPO
        if args.ppo:
            from train import SB3Policy
            methods.append(("PPO", ForceOffer(SB3Policy(PPO.load(Path(args.ppo) / "model.zip")), args.offer)))
        if args.ppo_horizon:
            from flexpark.agents.sb3_horizon import SB3HorizonPolicy
            methods.append(("PPO-horizon", ForceOffer(SB3HorizonPolicy(PPO.load(Path(args.ppo_horizon) / "model.zip")), args.offer)))
    return methods


class ForceOffer:
    """L'agent choisit les puissances ; l'offre est imposée comme pour les autres méthodes."""

    def __init__(self, inner, offer):
        if offer not in ("none", "all", "learned"):
            raise ValueError("Unknown offer mode")
        self.inner, self.offer, self.name = inner, offer, inner.name

    def act(self, env):
        a = np.array(self.inner.act(env), dtype=float)
        if self.offer != "learned":
            a[:env.n_ports] = 1.0 if self.offer == "all" else -1.0
        return a


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=ROOT / "configs" / "public_10.yaml")
    parser.add_argument("--drivers", default=ROOT / "configs" / "drivers.yaml")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--offer", choices=["none", "all", "learned"], default="none")
    parser.add_argument("--ppo", default=None, help="dossier d'un modèle PPO (observation de base)")
    parser.add_argument("--ppo-horizon", default=None, help="dossier d'un modèle PPO-horizon")
    parser.add_argument("--horizon", type=int, default=48, help="horizon du MPC (pas de 15 min)")
    parser.add_argument("--margin", type=int, default=2, help="marge du MPC avant le départ annoncé (pas)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.offer == "learned" and not (args.ppo or args.ppo_horizon):
        parser.error("--offer learned requires --ppo or --ppo-horizon")
    out = Path(args.out) if args.out else ROOT / "results" / f"methods_v2_{Path(args.config).stem}_{args.offer}.json"

    env = FlexParkEnv(args.config, args.drivers)
    results = {"meta": {**provenance(args.config, args.drivers, env), "config": Path(args.config).name, "offer": args.offer, "episodes": args.episodes,
                        "mpc_horizon": args.horizon, "mpc_margin": args.margin,
                        "ppo": args.ppo, "ppo_horizon": args.ppo_horizon}, "methods": {}}
    try:
        for label, policy in build_methods(args):
            timed = Timed(policy)
            days = []
            for seed in range(args.episodes):
                failures_before = getattr(policy, "solver_failures", 0)
                r = run_episode(env, timed, seed)
                r["solver_failures"] = getattr(policy, "solver_failures", 0) - failures_before
                day = {k: float(v) for k, v in r.items()}
                day["seed"] = seed
                day["date"] = env.ev2gym.sim_starting_date.isoformat()
                if label == "Oracle":
                    day["plan_value"] = policy.plan_value
                days.append(day)
            ms = 1000 * timed.seconds / max(timed.calls, 1)
            results["methods"][label] = {"days": days, "ms_per_decision": ms}
            J = [d["J"] for d in days]
            se = np.std(J, ddof=1) / np.sqrt(len(J)) if len(J) > 1 else 0.0
            print(f"{label:12s} J = {np.mean(J):7.2f} ± {se:4.2f} € | "
                  f"pénalité {np.mean([d['penalty'] for d in days]):5.2f} | V2G {np.mean([d['v2g_kwh'] for d in days]):5.1f} kWh | "
                  f"surcharge max {max(d['max_overload_kw'] for d in days):.2f} kW | {ms:6.1f} ms/décision")
    finally:
        env.close()

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    print(f"\nRésultats : {out}")


if __name__ == "__main__":
    main()
