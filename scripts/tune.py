"""Random search over hyperparameters, scored on the validation season.

Uses one extra week of report delay, the middle setting of the main experiment.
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


def run(job):
    algorithm, trial, params, seed, steps = job
    config = Config(history=1 if algorithm == "RPPO" else 4, extra_delay_weeks=1)
    policy = agents.train(algorithm, load_traces("train"), config, steps, seed, {algorithm: params})
    cost = evaluate(policy, load_traces("validation"), config, repeats=2)["cost"].mean()
    print(algorithm, trial, seed, round(cost), params, flush=True)
    return {"algorithm": algorithm, "trial": trial, "seed": seed, "cost": cost, **params}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    jobs = []
    for algorithm, space in SPACE.items():
        # Trial 0 is the library-style default, so tuning can only help.
        trials = [agents.DEFAULTS[algorithm]]
        trials += [{k: v[rng.integers(len(v))] for k, v in space.items()} for _ in range(args.trials - 1)]
        jobs += [(algorithm, t, p, s, args.steps) for t, p in enumerate(trials) for s in range(args.seeds)]
    with ProcessPoolExecutor(args.workers) as pool:
        runs = pd.DataFrame(pool.map(run, jobs))

    runs.to_csv(RESULTS / "tuning_runs.csv", index=False)
    best = {}
    for algorithm, group in runs.groupby("algorithm"):
        means = group.groupby("trial")["cost"].mean()
        best[algorithm] = next(j[2] for j in jobs if j[0] == algorithm and j[1] == means.idxmin())
        print(algorithm, "best", best[algorithm], "cost", round(means.min()), "default", round(means[0]))
    (RESULTS / "best_params.json").write_text(json.dumps(best, indent=2) + "\n")
