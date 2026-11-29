#    python scripts/evaluate.py                 # 10 journees
#    python scripts/evaluate.py --episodes 30

# chaque politique joue les journées de graines 0, 1, ..., n−1 

#Indicateur principal :  J = Σ_t (r_t − λ U_t)   (profit net de l'opérateur, €)


import argparse
import json
from pathlib import Path

import numpy as np

from flexpark.baselines.heuristics import all_heuristics
from flexpark.baselines.mpc import ContractMPC
from flexpark.envir.flexpark_env import FlexParkEnv

ROOT = Path(__file__).resolve().parents[1]


def run_episode(env: FlexParkEnv, policy, seed: int, on_step=None) -> dict:
    env.reset(seed=seed)
    totals = {"J": 0.0, "payment": 0.0, "grid": 0.0, "wear": 0.0, "penalty": 0.0,
              "missing_kwh": 0.0, "max_overload_kw": 0.0}
    departures, contracts = [], []
    done = False
    while not done:
        _, reward, terminated, truncated, info = env.step(policy.act(env))
        done = terminated or truncated
        totals["J"] += reward - info["terms"]["penalty"]
        for k in ("payment", "grid", "wear", "penalty"):
            totals[k] += info["terms"][k]
        totals["missing_kwh"] += info["cost"]
        totals["max_overload_kw"] = max(totals["max_overload_kw"], info["overload_kw"])
        departures += [e for e in info["events"] if e["type"] == "departure"]
        contracts += [e for e in info["events"] if e["type"] == "contract"]
        if on_step is not None:
            on_step(reward, info["terms"]["penalty"], info["events"])

    totals["n_evs"] = len(departures)
    totals["net_profit"] = totals["payment"] + totals["grid"] - totals["wear"]
    totals["satisfaction_pct"] = (
        100 * sum(e["satisfaction"] for e in departures) / len(departures) if departures else None
    )
    totals["guarantee_met_pct"] = (
        100 * sum(e["missing_kwh"] <= 0.01 for e in departures) / len(departures) if departures else None
    )
    totals["offered"] = sum(e["offered"] for e in contracts)
    totals["accepted"] = sum(e["accepted"] for e in contracts)
    totals["discount"] = sum(e["discount"] for e in departures)
    totals["v2g_kwh"] = sum(e["v2g_kwh"] for e in departures)
    return totals


def run_ev2gym_mpc(env: FlexParkEnv, seed: int, on_step=None) -> dict:
    """Run EV2Gym's economic MPC directly, with its original V2G permissions."""
    from ev2gym.baselines.mpc.eMPC import eMPC_V2G

    env.reset(seed=seed)
    sim = env.ev2gym
    policy = eMPC_V2G(sim, control_horizon=25)
    totals = dict.fromkeys(("grid", "payment", "wear", "missing_kwh", "v2g_kwh", "max_overload_kw"), 0.0)
    satisfaction = []
    done = False
    while not done:
        active = [ev for ev in env.port_evs() if ev is not None]
        action = policy.get_action(sim) if active else np.zeros(env.n_ports)
        _, reward, terminated, truncated, _ = sim.step(np.clip(action, -1, 1))
        totals["grid"] += reward
        payment = env.base_price * sum(ev.current_energy for ev in active)
        wear = env.battery_wear * sum(abs(ev.current_energy) for ev in active)
        totals["payment"] += payment
        totals["wear"] += wear
        totals["v2g_kwh"] += sum(max(0, -ev.current_energy) for ev in active)
        totals["max_overload_kw"] = max(
            totals["max_overload_kw"], sum(tr.get_how_overloaded() for tr in sim.transformers)
        )
        leaving = list(sim.departing_evs)
        if terminated:
            leaving += [ev for ev in env.port_evs() if ev is not None]
        missing = [
            max(0, max(ev.desired_capacity, ev.battery_capacity_at_arrival) - ev.current_capacity)
            for ev in leaving
        ]
        totals["missing_kwh"] += sum(missing)
        satisfaction.extend(ev.get_user_satisfaction() for ev in leaving)
        if on_step is not None:
            events = [{"type": "departure", "e_departure": float(ev.current_capacity),
                       "missing_kwh": float(shortfall), "satisfaction": float(ev.get_user_satisfaction())}
                      for ev, shortfall in zip(leaving, missing)]
            events.extend({"type": "arrival"} for _ in range(sim.current_ev_arrived))
            on_step(reward + payment - wear, env.penalty * sum(missing), events)
        done = terminated or truncated
    net_profit = totals["payment"] + totals["grid"] - totals["wear"]
    penalty = env.penalty * totals["missing_kwh"]
    return {
        "seed": seed,
        **{key: float(value) for key, value in totals.items()},
        "net_profit": float(net_profit),
        "penalty": float(penalty),
        "J": float(net_profit - penalty),
        "satisfaction_pct": 100 * sum(satisfaction) / len(satisfaction) if satisfaction else None,
        "n_evs": len(satisfaction),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=ROOT / "configs" / "workplace_10.yaml")
    parser.add_argument("--drivers", default=ROOT / "configs" / "drivers.yaml")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--mpc", action="store_true", help="Include MPC and its contract/departure controls")
    parser.add_argument("--mpc-buffer", type=int, default=1, help="Earlier planning deadline in steps")
    parser.add_argument("--ev2gym-mpc", action="store_true", help="Run bundled EV2Gym eMPC with Gurobi")
    parser.add_argument("--ev2gym-mpc-only", action="store_true", help="Evaluate only bundled EV2Gym eMPC")
    parser.add_argument("--fitted-q", type=Path, help="Include a fitted Q checkpoint from train_soft_q.py")
    parser.add_argument("--out", default=ROOT / "results" / "heuristics.json")
    args = parser.parse_args()
    if args.episodes < 1 or args.seed_start < 0 or args.mpc_buffer < 0:
        parser.error("episodes must be positive; seed-start and mpc-buffer must be nonnegative")
    if args.ev2gym_mpc_only and args.fitted_q:
        parser.error("--fitted-q cannot be combined with --ev2gym-mpc-only")

    env = FlexParkEnv(args.config, args.drivers)
    results = {}
    try:
        seeds = range(args.seed_start, args.seed_start + args.episodes)
        policies = [] if args.ev2gym_mpc_only else all_heuristics()
        if args.mpc and not args.ev2gym_mpc_only:
            policies += [
                ContractMPC(buffer_steps=args.mpc_buffer),
                ContractMPC("none", buffer_steps=args.mpc_buffer),
                ContractMPC("all", buffer_steps=args.mpc_buffer),
                ContractMPC("none", exact_departures=True),
            ]
        if args.fitted_q:
            import torch
            from flexpark.agents.soft_q import FittedQPolicy

            torch.set_num_threads(1)
            policies.append(FittedQPolicy(torch.load(args.fitted_q, map_location="cpu", weights_only=True)))
        for policy in policies:
            runs = [{"seed": seed, **run_episode(env, policy, seed)} for seed in seeds]
            results[policy.name] = runs
            mean = {k: np.mean([r[k] for r in runs if r[k] is not None])
                    for k in runs[0] if any(r[k] is not None for r in runs)}
            std_J = np.std([r["J"] for r in runs])
            print(f"{policy.name:28s} J = {mean['J']:7.2f} ± {std_J:5.2f} € | "
                  f"paiement {mean['payment']:6.2f}  réseau {mean['grid']:6.2f}  "
                  f"usure {mean['wear']:5.2f}  pénalité {mean['penalty']:5.2f} | "
                  f"acceptés {mean['accepted']:4.1f}/{mean['n_evs']:4.1f}  "
                  f"rabais {mean['discount']:5.2f}  V2G {mean['v2g_kwh']:5.1f} kWh | "
                  f"satisfaction {mean.get('satisfaction_pct', float('nan')):5.1f}% | "
                  f"surcharge max {mean['max_overload_kw']:.2f} kW", flush=True)
        if args.ev2gym_mpc or args.ev2gym_mpc_only:
            import gurobipy as gp

            gp.setParam("OutputFlag", 0)
            gp.setParam("Threads", 1)
            runs = [run_ev2gym_mpc(env, seed) for seed in seeds]
            results["EV2Gym eMPC (25 steps)"] = runs
            satisfaction = [r["satisfaction_pct"] for r in runs if r["satisfaction_pct"] is not None]
            print(f"EV2Gym eMPC | J {np.mean([r['J'] for r in runs]):.2f} € | "
                  f"réseau {np.mean([r['grid'] for r in runs]):.2f} € | "
                  f"satisfaction {np.mean(satisfaction) if satisfaction else float('nan'):.1f}%", flush=True)
    finally:
        env.close()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
