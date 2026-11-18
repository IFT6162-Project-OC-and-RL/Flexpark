"""Train scratch PPO for continuous EV dispatch (or the legacy offer pilot)."""

import argparse
import json
from itertools import count
from pathlib import Path

import torch

from flexpark.agents.imitation import warm_start
from flexpark.agents.networks import ActorCritic, DispatchActorCritic, ResidualActorCritic
from flexpark.agents.ppo import RolloutCollector, ppo_update, save_checkpoint


def train(env, args, teacher_env=None):
    torch.manual_seed(args.seed)
    demo_seeds = list(range(args.seed, args.seed + args.demo_days)) if teacher_env is not None else []
    collector = RolloutCollector(env, count(args.seed + len(demo_seeds)))
    actor = {"dispatch": DispatchActorCritic, "offers": ActorCritic, "residual": ResidualActorCritic}[args.policy]
    model = actor(collector.obs.size, collector.mask.size, args.hidden_size)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if teacher_env is not None:
        metrics = warm_start(teacher_env, model, demo_seeds, epochs=args.demo_epochs)
        model.pin_reference()
        print(json.dumps({"phase": "charge_only_imitation", **metrics}), flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    completed = 0
    while completed < args.total_steps:
        steps = min(args.rollout_steps, args.total_steps - completed)
        previous_episodes = len(collector.episode_returns)
        rollout = collector.collect(model, steps, args.gamma, args.gae_lambda)
        metrics = ppo_update(model, optimizer, rollout, args.epochs, args.minibatch_size,
                             args.clip_coef, args.value_coef, args.entropy_coef)
        completed += steps
        returns = collector.episode_returns[previous_episodes:]
        print(json.dumps({
            "steps": completed, "episodes": len(collector.episode_returns),
            "mean_completed_return": sum(returns) / len(returns) if returns else None,
            **metrics,
        }), flush=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(args.checkpoint, model, demo_seeds + collector.used_seeds)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/workplace_10.yaml")
    parser.add_argument("--policy", choices=("dispatch", "offers", "residual"), default="dispatch")
    parser.add_argument("--demo-days", type=int, default=32)
    parser.add_argument("--demo-epochs", type=int, default=12)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=0, help="Torch seed and first training calendar")
    parser.add_argument("--total-steps", type=int, default=8192)
    parser.add_argument("--rollout-steps", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=64)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    args = parser.parse_args(argv)
    if args.checkpoint is None:
        args.checkpoint = Path("results") / {"dispatch": "dispatch_ppo.pt", "offers": "ppo.pt", "residual": "residual_ppo.pt"}[args.policy]
    for name in ("total_steps", "rollout_steps", "epochs", "minibatch_size", "hidden_size"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.seed < 0 or not (0 <= args.gamma <= 1 and 0 <= args.gae_lambda <= 1):
        parser.error("seed must be nonnegative and gamma and GAE lambda must be in [0, 1]")
    if not (args.learning_rate > 0 and 0 < args.clip_coef < 1
            and args.value_coef > 0 and args.entropy_coef >= 0):
        parser.error("require positive learning rate and value coefficient, clip in (0, 1), "
                     "and nonnegative entropy coefficient")

    if args.policy == "residual" and min(args.demo_days, args.demo_epochs) < 1:
        parser.error("residual policy requires positive --demo-days and --demo-epochs")
    from flexpark.envir.flexpark_env import DispatchEnv, FlexParkEnv, ResidualDispatchEnv

    env_type = {"dispatch": DispatchEnv, "offers": FlexParkEnv, "residual": ResidualDispatchEnv}[args.policy]
    teacher_env = DispatchEnv(args.config) if args.policy == "residual" else None
    train(env_type(args.config), args, teacher_env)


if __name__ == "__main__":
    main()
