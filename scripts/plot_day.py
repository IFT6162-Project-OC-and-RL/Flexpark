"""Visualize dispatch and realized profit on a matched day."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("results/dispatch_evaluation"))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    days = {}
    with (args.directory / "trajectories.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            days.setdefault(row["seed"], {}).setdefault(row["policy"], []).append(row)
    if not days or (args.seed is not None and args.seed not in days):
        parser.error("requested day is not in the trajectory file")
    seed = args.seed if args.seed is not None else max(
        days, key=lambda s: sum(r["info"]["discharged_kwh"] for r in days[s]["ppo"]))
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(11, 8), layout="constrained")
    for policy, rows in days[seed].items():
        steps = [r["step"] for r in rows]
        kw = [sum(r["info"]["transformer_power_kw"]) for r in rows]
        axes[0].step(steps, kw, where="post", label=policy)
        axes[1].step(steps, np.cumsum([r["reward"] for r in rows]), where="post", label=policy)
        axes[2].step(steps, np.cumsum([r["info"]["discharged_kwh"] for r in rows]), where="post", label=policy)
    axes[0].set(ylabel="Net transformer kW", title=f"Matched workplace day (seed {seed})")
    axes[1].set(ylabel="Cumulative reward (EUR)")
    axes[2].set(ylabel="Cumulative EV export (kWh)", xlabel="15-minute interval")
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        if labels:
            unique = dict(zip(labels, handles))
            ax.legend(unique.values(), unique.keys())
    output = args.directory / "day.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
