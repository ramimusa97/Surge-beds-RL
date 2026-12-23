"""Two rounds of hyperparameter search, scored on the validation season.

Round 1 screens random configurations with short training. Round 2 retrains the best few at the
full training length with new seeds, because short runs favour settings that learn fast and then
become unstable. Both use one extra week of report delay, the middle setting of the main experiment.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from common import RESULTS

from surge_rl import agents
from surge_rl.data import load_traces
from surge_rl.env import Config
from surge_rl.evaluate import evaluate

SPACE = {
    "DQN": {"learning_rate": [1e-4, 3e-4, 1e-3, 3e-3], "width": [32, 64, 128], "gamma": [0.9, 0.95, 0.99, 1.0],
            "exploration_fraction": [0.2, 0.4, 0.6], "target_update_interval": [500, 1_000, 4_000]},
    "PPO": {"learning_rate": [1e-4, 3e-4, 1e-3, 3e-3], "width": [32, 64, 128], "gamma": [0.9, 0.95, 0.99, 1.0],
            "ent_coef": [0.0, 0.005, 0.02], "gae_lambda": [0.8, 0.9, 0.95]},
}
SPACE["RPPO"] = SPACE["PPO"]


FINALISTS = {"DQN": 4, "PPO": 4, "RPPO": 3}


def run(job):
    algorithm, trial, params, seed, steps = job
    config = Config(history=1 if algorithm == "RPPO" else 4, extra_delay_weeks=1)
    policy = agents.train(algorithm, load_traces("train"), config, steps, seed, {algorithm: params})
    cost = evaluate(policy, load_traces("validation"), config, repeats=2)["cost"].mean()
    print(algorithm, trial, seed, round(cost), params, flush=True)
    return {"algorithm": algorithm, "trial": trial, "seed": seed, "cost": cost, "params": json.dumps(params)}


def search(jobs, workers, name):
    with ProcessPoolExecutor(workers) as pool:
        runs = pd.DataFrame(pool.map(run, jobs))
    runs.to_csv(RESULTS / f"tuning_{name}.csv", index=False)
    return runs


def round_one(args):
    rng = np.random.default_rng(0)
    jobs = []
    for algorithm, space in SPACE.items():
        trials = [agents.DEFAULTS[algorithm]]
        trials += [{k: v[rng.integers(len(v))] for k, v in space.items()} for _ in range(args.trials - 1)]
        jobs += [(algorithm, t, p, s, args.steps // 2) for t, p in enumerate(trials) for s in range(2)]
    search(jobs, args.workers, "round1")


def round_two(args):
    runs = pd.read_csv(RESULTS / "tuning_round1.csv")
    jobs = []
    for algorithm, keep in FINALISTS.items():
        ranked = runs[runs["algorithm"] == algorithm].groupby("params")["cost"].mean().sort_values()
        finalists = [json.loads(p) for p in ranked.index[:keep]]
        if algorithm != "DQN":
            finalists += [{**p, "lr_decay": True} for p in finalists]
        jobs += [(algorithm, t, p, s, args.steps) for t, p in enumerate(finalists) for s in (100, 101, 102)]
    runs = search(jobs, args.workers, "round2")
    best = {}
    for algorithm, group in runs.groupby("algorithm"):
        best[algorithm] = json.loads(group.groupby("params")["cost"].mean().idxmin())
        print(algorithm, "best", best[algorithm])
    (RESULTS / "best_params.json").write_text(json.dumps(best, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, choices=[1, 2])
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.round != 2:
        round_one(args)
    if args.round != 1:
        round_two(args)
