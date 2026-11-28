#    python scripts/evaluate.py                 # 10 journees
#    python scripts/evaluate.py --episodes 30

# chaque politique joue les journées de graines 0, 1, ..., n−1 

#Indicateur principal :  J = Σ_t (r_t − λ U_t)   (profit net de l'opérateur, €)


import argparse
import json
from pathlib import Path

import numpy as np

from flexpark.baselines.heuristics import all_heuristics
from flexpark.envir.flexpark_env import FlexParkEnv

ROOT = Path(__file__).resolve().parents[1]


def run_episode(env: FlexParkEnv, policy, seed: int) -> dict:
    env.reset(seed=seed)
    totals = {"J": 0.0, "payment": 0.0, "grid": 0.0, "wear": 0.0, "penalty": 0.0,
              "missing_kwh": 0.0, "max_overload_kw": 0.0}
    departures, contracts = [], []
    done = False
    while not done:
        _, reward, terminated, truncated, info = env.step(policy.act(env))
        done = terminated or truncated
        totals["J"] += (info["terms"]["payment"] + info["terms"]["grid"]
                        - info["terms"]["wear"] - info["terms"]["penalty"])
        for k in ("payment", "grid", "wear", "penalty"):
            totals[k] += info["terms"][k]
        totals["missing_kwh"] += info["cost"]
        totals["max_overload_kw"] = max(totals["max_overload_kw"], info["overload_kw"])
        departures += [e for e in info["events"] if e["type"] == "departure"]
        contracts += [e for e in info["events"] if e["type"] == "contract"]

    totals["n_evs"] = len(departures)
    totals["offered"] = sum(e["offered"] for e in contracts)
    totals["accepted"] = sum(e["accepted"] for e in contracts)
    totals["discount"] = sum(e["discount"] for e in departures)
    totals["v2g_kwh"] = sum(e["v2g_kwh"] for e in departures)
    return totals


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=ROOT / "configs" / "workplace_10.yaml")
    parser.add_argument("--drivers", default=ROOT / "configs" / "drivers.yaml")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--out", default=ROOT / "results" / "heuristics.json")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")

    env = FlexParkEnv(args.config, args.drivers)
    results = {}
    try:
        for policy in all_heuristics():
            runs = [run_episode(env, policy, seed) for seed in range(args.episodes)]
            results[policy.name] = runs
            mean = {k: np.mean([r[k] for r in runs]) for k in runs[0]}
            std_J = np.std([r["J"] for r in runs])
            print(f"{policy.name:28s} J = {mean['J']:7.2f} ± {std_J:5.2f} € | "
                  f"paiement {mean['payment']:6.2f}  réseau {mean['grid']:6.2f}  "
                  f"usure {mean['wear']:5.2f}  pénalité {mean['penalty']:5.2f} | "
                  f"acceptés {mean['accepted']:4.1f}/{mean['n_evs']:4.1f}  "
                  f"rabais {mean['discount']:5.2f}  V2G {mean['v2g_kwh']:5.1f} kWh | "
                  f"surcharge max {mean['max_overload_kw']:.2f} kW")
    finally:
        env.close()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
