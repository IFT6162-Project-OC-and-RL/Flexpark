"""Compare PPO and heuristic policies on paired, held-out seed calendars."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from flexpark.agents.ppo import load_checkpoint


POLICIES = ("no_offers", "all_eligible", "positive_incremental", "ppo")
DISPATCH_POLICIES = ("charge_only", "heuristic_v2g", "ppo")
METRICS = ("profit", "shortfall_kwh", "original_shortfall_kwh", "charged_kwh",
           "discharged_kwh", "accepted", "departures", "overload_kwh",
           "idle_outside_count", "safety_violation", "customer_savings")


def _jsonable(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return _jsonable(value.tolist())
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if value is None or isinstance(value, (str, int)):
        return value
    return str(value)


def evaluate(env_factory, model, seeds, trajectory_log, bootstrap_samples=5000):
    """Log episodes and summarize undiscounted returns per seed and policy."""
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or bootstrap_samples < 1:
        raise ValueError("evaluation needs unique seeds and a positive bootstrap count")
    device = next(model.parameters()).device
    residual = model.policy_type == "residual_dispatch"
    dispatch = residual or model.policy_type == "dispatch"
    policies = (*DISPATCH_POLICIES[:-1], "guarded_full", "ppo") if residual else DISPATCH_POLICIES if dispatch else POLICIES
    episodes = {policy: [] for policy in policies}
    for seed in seeds:
        matched_visits = None
        for policy in policies:
            env = env_factory()
            obs, mask = env.reset(seed=seed)
            total_reward = 0.0
            total_offers = steps = 0
            totals = dict.fromkeys(METRICS, 0.0)
            visits = []
            done = False
            while not done:
                if policy in ("charge_only", "heuristic_v2g"):
                    actions = env.baseline_actions(allow_v2g=policy == "heuristic_v2g")
                elif policy == "guarded_full":
                    actions = -mask.astype(float)
                elif policy == "no_offers":
                    actions = np.zeros_like(mask)
                elif policy == "all_eligible":
                    actions = mask
                elif policy == "positive_incremental":
                    actions = env.profitable_offers()
                else:
                    if obs.shape != (model.obs_dim,) or mask.shape != (model.n_ports,):
                        raise ValueError("checkpoint observation/action dimensions do not match environment")
                    action, _, _ = model.act(
                        torch.as_tensor(obs, dtype=torch.float32, device=device),
                        torch.as_tensor(mask, dtype=torch.bool, device=device), deterministic=True,
                    )
                    actions = action.cpu().numpy()
                if not dispatch:
                    actions = (np.asarray(actions, dtype=bool) & mask).astype(np.int8)
                record = {
                    "seed": seed, "policy": policy, "step": steps,
                    "observation": obs.tolist(), "mask": mask.tolist(),
                    "dispatch_request" if dispatch else "offers": actions.tolist(),
                }
                if residual and policy in ("charge_only", "heuristic_v2g"):
                    obs, mask, reward, done, info = env.step_baseline(actions)
                else:
                    obs, mask, reward, done, info = env.step(actions)
                record.update(reward=float(reward), done=bool(done), info=_jsonable(info))
                trajectory_log.write(json.dumps(record, allow_nan=False) + "\n")
                total_reward += record["reward"]
                total_offers += info["offers"] if dispatch else sum(record["offers"])
                if dispatch:
                    visits.extend(info["arrival_visits"])
                for metric in METRICS:
                    totals[metric] += float(info.get(metric, 0.0))
                steps += 1
            if dispatch:
                if steps != env.horizon or totals["safety_violation"]:
                    raise RuntimeError(f"Incomplete or unsafe day for {policy}, seed {seed}; inspect the trajectory log")
                if matched_visits is None:
                    matched_visits = visits
                elif visits != matched_visits:
                    raise RuntimeError(f"Unmatched visits or contract responses for seed {seed}")
            episodes[policy].append({
                "seed": seed, "return": total_reward, "offers": total_offers, "steps": steps, **totals,
            })

    returns = {p: np.array([row["return"] for row in rows]) for p, rows in episodes.items()}
    stats = {
        p: {
            "mean_return": float(returns[p].mean()),
            "return_std": float(returns[p].std(ddof=1)) if len(seeds) > 1 else None,
            "mean_offers": float(np.mean([row["offers"] for row in rows])),
            **{f"mean_{metric}": float(np.mean([row[metric] for row in rows])) for metric in METRICS},
        }
        for p, rows in episodes.items()
    }
    rng = np.random.default_rng(0)
    comparisons = {}
    for baseline in policies[:-1]:
        differences = returns["ppo"] - returns[baseline]
        ci = None
        if len(seeds) > 1:
            draws = rng.choice(differences, size=(bootstrap_samples, len(seeds))).mean(axis=1)
            ci = np.quantile(draws, [0.025, 0.975]).tolist()
        comparisons[baseline] = {
            "mean_return_difference": float(differences.mean()), "ci95": ci,
        }
    return {
        "seeds": seeds, "policy_type": model.policy_type, "policies": stats, "ppo_minus_baseline": comparisons,
        "uncertainty": {"method": "paired seed percentile bootstrap", "samples": bootstrap_samples},
        "episodes": episodes,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/workplace_10.yaml")
    parser.add_argument("--checkpoint", type=Path, default=Path("results/dispatch_ppo.pt"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed-start", type=int, default=1_000_000)
    parser.add_argument("--episodes", type=int, default=20, help="Number of paired seed calendars")
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    args = parser.parse_args(argv)
    if args.seed_start < 0 or args.episodes < 1 or args.bootstrap_samples < 1:
        parser.error("require a nonnegative seed start and positive episode and bootstrap counts")
    model, train_seeds = load_checkpoint(args.checkpoint)
    seeds = range(args.seed_start, args.seed_start + args.episodes)
    overlap = set(train_seeds).intersection(seeds)
    if overlap:
        parser.error(f"evaluation calendars overlap training (e.g. seed {min(overlap)})")

    from flexpark.envir.flexpark_env import DispatchEnv, FlexParkEnv, ResidualDispatchEnv

    env_type = {"dispatch": DispatchEnv, "residual_dispatch": ResidualDispatchEnv, "bernoulli": FlexParkEnv}[model.policy_type]
    if args.output_dir is None:
        args.output_dir = Path("results") / {"dispatch": "dispatch_evaluation", "residual_dispatch": "residual_evaluation", "bernoulli": "evaluation"}[model.policy_type]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "trajectories.jsonl").open("w", encoding="utf-8") as log:
        summary = evaluate(lambda: env_type(args.config), model, seeds, log, args.bootstrap_samples)
    summary_text = json.dumps(summary, indent=2, allow_nan=False)
    (args.output_dir / "summary.json").write_text(summary_text + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
