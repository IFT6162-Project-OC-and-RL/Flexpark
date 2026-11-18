"""Standalone AFAP reproduction of EV2Gym Table VII."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from flexpark.simulator import ROOT, STOCK, make_simulator


def run(config, seed):
    sim = make_simulator(config, seed)
    sim.reset(seed=seed)
    for step in range(sim.simulation_length):
        # AFAP requests maximum current on each occupied port, ignoring prices.
        actions = np.array([ev is not None for cs in sim.charging_stations
                            for ev in cs.evs_connected], dtype=float)
        _, _, terminated, truncated, info = sim.step(actions)
        if terminated or truncated:
            if step + 1 != sim.simulation_length:
                raise RuntimeError(f"AFAP episode {seed} stopped early at step {step + 1}")
            return {"seed": seed, "profit_eur": float(info["total_profits"])}
    raise RuntimeError("EV2Gym did not finish the episode")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock", action="store_true", help="Use the unchanged 25-port demo preset")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("episodes must be positive and seed nonnegative")
    config = STOCK if args.stock else ROOT / "configs/benchmark_table_vii.yaml"
    runs = [run(config, seed) for seed in range(args.seed, args.seed + args.episodes)]
    values = [row["profit_eur"] for row in runs]
    summary = {"config": str(config.relative_to(ROOT)), "ev2gym_version": "vendored 2.0.0",
               "episodes": len(values), "mean_eur": mean(values),
               "sample_sd_eur": stdev(values) if len(values) > 1 else None}
    if not args.stock:
        summary.update(published_mean_eur=-23.4, published_sd_eur=6.4,
                       difference_eur=mean(values) + 23.4)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({**summary, "runs": runs}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
