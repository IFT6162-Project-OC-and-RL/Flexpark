"""Train and benchmark fitted Q-learning with and without entropy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from evaluate import ROOT, run_episode
from flexpark.agents.soft_q import (
    DECISION_STEPS, FIXED_ACTION, SETTINGS, FittedQPolicy, QNetwork, bellman_target,
    mpc_settings, observation,
)
from flexpark.envir.flexpark_env import FlexParkEnv


SITES = ("workplace", "public")
REPLAY_FIELDS = ("states", "actions", "rewards", "next_states", "terminal")
TRAIN_SEED_START = 10_000
VALIDATION_SEED_START = 2_000
TEST_SEED_START = 3_000


def collect(job):
    site, drivers, seeds = job
    env = FlexParkEnv(ROOT / "configs" / f"{site}_10.yaml", drivers)
    controllers = mpc_settings()
    records = []
    try:
        for seed in seeds:
            rng = np.random.default_rng(seed + 50_000 * SITES.index(site))
            env.reset(seed=seed)
            state = observation(env)
            done = False
            while not done:
                index = FIXED_ACTION if rng.random() < 0.25 else int(rng.integers(len(SETTINGS)))
                reward = 0.0
                for _ in range(DECISION_STEPS):
                    _, step_reward, terminated, truncated, info = env.step(controllers[index].act(env))
                    reward += step_reward - info["terms"]["penalty"]
                    done = terminated or truncated
                    if done:
                        break
                next_state = np.zeros_like(state) if done else observation(env)
                records.append((state, index, reward, next_state, done))
                state = next_state
    finally:
        env.close()
    return tuple(np.asarray(column) for column in zip(*records))


def benchmark(job):
    site, drivers, seeds, checkpoints = job
    torch.set_num_threads(1)
    env = FlexParkEnv(ROOT / "configs" / f"{site}_10.yaml", drivers)
    fixed = mpc_settings()[FIXED_ACTION]
    fixed.name = "Fixed MPC"
    policies = [fixed] + [FittedQPolicy(torch.load(path, map_location="cpu", weights_only=True))
                          for path in checkpoints]
    rows = []
    try:
        for policy in policies:
            for seed in seeds:
                row = run_episode(env, policy, seed)
                if isinstance(policy, FittedQPolicy):
                    row["mpc_settings_selected"] = policy.action_counts.copy()
                    policy.action_counts[:] = [0] * len(SETTINGS)
                rows.append({"site": site, "policy": policy.name, "seed": seed, **row})
    finally:
        env.close()
    return rows


def split_jobs(drivers, first_seed, days, workers):
    for site in SITES:
        chunks = min(days, max(1, workers // len(SITES)))
        for seeds in np.array_split(np.arange(first_seed, first_seed + days), chunks):
            yield site, drivers, seeds.tolist()


def fit(replay, temperature, args, device):
    torch.manual_seed(args.seed)
    states = torch.as_tensor(replay["states"], dtype=torch.float32, device=device)
    next_states = torch.as_tensor(replay["next_states"], dtype=torch.float32, device=device)
    actions = torch.as_tensor(replay["actions"], dtype=torch.long, device=device)
    rewards = torch.as_tensor(replay["rewards"], dtype=torch.float32, device=device)
    terminal = torch.as_tensor(replay["terminal"], dtype=torch.bool, device=device)
    mean = states.mean(0)
    scale = states.std(0, unbiased=False).clamp_min(0.03)
    states = (states - mean) / scale
    next_states = (next_states - mean) / scale

    model = QNetwork(states.shape[1], args.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    losses = []
    for iteration in range(args.iterations):
        with torch.no_grad():
            next_q = torch.cat([model(batch) for batch in next_states.split(4096)])
            targets = bellman_target(rewards, next_q, terminal, temperature)
        shuffled = torch.randperm(len(states), device=device)
        batch_losses = []
        for indices in shuffled.split(args.batch_size):
            predictions = model(states[indices]).gather(1, actions[indices, None]).squeeze(1)
            loss = F.smooth_l1_loss(predictions, targets[indices], beta=0.5)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            batch_losses.append(loss.detach())
        losses.append(float(torch.stack(batch_losses).mean()))
        if (iteration + 1) % 20 == 0 or iteration + 1 == args.iterations:
            print(f"Temperature {temperature:g}, fit {iteration + 1}/{args.iterations}, "
                  f"Bellman loss {losses[-1]:.4f}", flush=True)
    return {"temperature": temperature, "width": args.width, "mean": mean.cpu(), "scale": scale.cpu(),
            "model": {key: value.cpu() for key, value in model.state_dict().items()}}, losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drivers", type=Path, default=ROOT / "configs" / "drivers.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "soft_q")
    parser.add_argument("--train-days", type=int, default=400, help="Days per site")
    parser.add_argument("--validation-days", type=int, default=30, help="Days per site")
    parser.add_argument("--test-days", type=int, default=100, help="Days per site")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--temperatures", type=float, nargs="+", default=[0.02, 0.08])
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    sizes = (args.train_days, args.validation_days, args.test_days, args.iterations, args.width,
             args.batch_size, args.workers)
    if min(sizes) < 1 or max(args.validation_days, args.test_days) > 1000:
        parser.error("Use positive sizes, with at most 1000 days per site for validation and test.")
    if any(not np.isfinite(t) or t <= 0 for t in args.temperatures):
        parser.error("Provide positive finite temperatures. The zero-temperature control is automatic.")
    args.out.mkdir(parents=True, exist_ok=True)
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    print(f"Training on {torch.cuda.get_device_name(device if device != 'cuda' else None) if device.startswith('cuda') else device}",
          flush=True)

    # All temperatures receive the same exploratory rollouts and initialization.
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = split_jobs(args.drivers, TRAIN_SEED_START, args.train_days, args.workers)
        chunks = list(pool.map(collect, jobs))
        replay = {field: np.concatenate(columns) for field, columns in zip(REPLAY_FIELDS, zip(*chunks))}
        print(f"Collected {len(replay['actions'])} transitions over {2 * args.train_days} days.", flush=True)
        checkpoints, losses = {}, {}
        for temperature in (0.0, *dict.fromkeys(args.temperatures)):
            checkpoint, loss = fit(replay, temperature, args, device)
            path = args.out / f"q_{temperature:g}.pt"
            torch.save(checkpoint, path)
            checkpoints[temperature] = path
            losses[f"{temperature:g}"] = loss

        validation_jobs = split_jobs(args.drivers, VALIDATION_SEED_START, args.validation_days, args.workers)
        validation = [row for chunk in pool.map(
            benchmark, [(*job, tuple(checkpoints.values())) for job in validation_jobs]
        ) for row in chunk]
        best = max(args.temperatures, key=lambda t: np.mean(
            [row["J"] for row in validation if row["policy"] == f"Fitted Q (entropy {t:g})"]
        ))
        print(f"Validation selected entropy temperature {best:g}. Running held-out comparison.", flush=True)
        test_jobs = split_jobs(args.drivers, TEST_SEED_START, args.test_days, args.workers)
        test = [row for chunk in pool.map(
            benchmark, [(*job, (checkpoints[0.0], checkpoints[best])) for job in test_jobs]
        ) for row in chunk]

    result = {"temperature": best, "training_days_per_site": args.train_days,
              "training_transitions": len(replay["actions"]), "settings": SETTINGS,
              "decision_steps": DECISION_STEPS, "seed": args.seed, "device": device,
              "validation": validation, "test": test, "loss": losses}
    path = args.out / "benchmark.json"
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
