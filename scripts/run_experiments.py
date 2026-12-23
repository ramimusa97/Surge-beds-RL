"""Tune rules, train agents, and score everything on the validation season.

Usage:
    python scripts/run_experiments.py --steps 300000 --seeds 3

The 2025-26 test season is never touched here. Score it once, at the very end, with --split test.
"""
import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from surge_rl import policies, tabular
from surge_rl.data import load_traces
from surge_rl.env import Config, SurgeBedEnv
from surge_rl.evaluate import evaluate

RESULTS = Path(__file__).resolve().parents[1] / "results"


def score_rules(split, delay):
    """Tune each rule on the training seasons, then score it on `split`."""
    train, held_out = load_traces("train"), load_traces(split)
    config = Config(extra_delay_weeks=delay)

    def score(policy):
        return evaluate(policy, train, config, repeats=2)["cost"].mean()

    margins = np.round(np.arange(0.9, 2.01, 0.1), 2)
    grids = {
        "Fixed beds": (policies.fixed, [(b,) for b in range(0, 241, 30)]),
        "Reactive rule": (policies.reactive, [(m,) for m in margins]),
        "Trend rule": (policies.trend, list(itertools.product(margins, (0.5, 1.0, 1.5, 2.0, 3.0)))),
    }
    frames = [evaluate(None, held_out, config).assign(policy="Perfect foresight", seed=0),
              evaluate(policies.fixed(0), held_out, config).assign(policy="No surge beds", seed=0)]
    for name, (make, grid) in grids.items():
        best = policies.tune(make, grid, score)
        print(f"delay {delay}: {name} tuned to {tuple(float(b) for b in best)}", flush=True)
        frames.append(evaluate(make(*best), held_out, config).assign(policy=name, seed=0))
    return pd.concat(frames).assign(delay=delay)


def train_agent(job):
    """Train one agent with one seed and score it on `split`."""
    name, seed, steps, split, delay = job
    train, held_out = load_traces("train"), load_traces(split)
    history = 4 if name.endswith("4 reports") else 1
    config = Config(history=history, extra_delay_weeks=delay)
    env = SurgeBedEnv(train, config, augment=True)

    if name == "Q-learning":
        policy = tabular.greedy(tabular.train(env, steps // 25, seed))
    else:
        import torch
        from stable_baselines3 import DQN, PPO

        torch.set_num_threads(1)
        shared = dict(seed=seed, gamma=0.99, policy_kwargs={"net_arch": [64, 64]}, device="cpu")
        if name.startswith("DQN"):
            model = DQN("MlpPolicy", env, learning_rate=5e-4, buffer_size=100_000, learning_starts=2_000,
                        batch_size=64, train_freq=4, target_update_interval=1_000,
                        exploration_fraction=0.4, exploration_final_eps=0.05, **shared)
        else:
            model = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=2_000, batch_size=100,
                        n_epochs=10, ent_coef=0.005, **shared)
        model.learn(steps)

        def policy(env, obs):
            return int(model.predict(obs, deterministic=True)[0])

    print("trained", name, "seed", seed, "delay", delay, flush=True)
    return evaluate(policy, held_out, config).assign(policy=name, seed=seed, delay=delay)


def summarise(runs):
    """Mean cost per season, the gap to perfect foresight, and the spread between training seeds."""
    per_seed = runs.groupby(["delay", "policy", "seed"])[["cost", "uncovered", "bed_days"]].mean()
    table = per_seed.groupby(["delay", "policy"]).mean()
    table["cost_seed_sd"] = per_seed["cost"].groupby(["delay", "policy"]).std().fillna(0)
    bound = table["cost"].xs("Perfect foresight", level="policy")
    table["gap_pct"] = 100 * (table["cost"] / bound.reindex(table.index, level="delay") - 1)
    return table.sort_values(["delay", "cost"]).round(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--delays", type=int, nargs="+", default=[0, 2])
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    agents = ["Q-learning", "DQN, 1 report", "DQN, 4 reports", "PPO, 1 report", "PPO, 4 reports"]
    jobs = [(a, s, args.steps, args.split, d) for d in args.delays for s in range(args.seeds) for a in agents]
    with ProcessPoolExecutor(args.workers) as pool:
        rules = [pool.submit(score_rules, args.split, d) for d in args.delays]
        frames = list(pool.map(train_agent, jobs)) + [r.result() for r in rules]
    runs = pd.concat(frames, ignore_index=True)
    RESULTS.mkdir(exist_ok=True)
    runs.round(2).to_csv(RESULTS / f"{args.split}_runs.csv", index=False)
    table = summarise(runs)
    table.to_csv(RESULTS / f"{args.split}_summary.csv")
    print(table.to_string())
