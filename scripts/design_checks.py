"""Design checks: does the agent need the week number, and how varied must training seasons be?"""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from common import RESULTS

from surge_rl import agents
from surge_rl.data import load_traces
from surge_rl.env import Config
from surge_rl.evaluate import evaluate


def run(job):
    algorithm, show_week, augment, seed = job
    config = Config(history=4, extra_delay_weeks=1, show_week=show_week)
    policy = agents.train(algorithm, load_traces("train"), config, 200_000, seed, augment=augment)
    return {"algorithm": algorithm, "show_week": show_week, "augment": augment, "seed": seed,
            **{f"{s}_cost": evaluate(policy, load_traces(s), config, repeats=2)["cost"].mean()
               for s in ("train", "validation")}}


if __name__ == "__main__":
    settings = [(True, "none"), (True, "simple"), (True, "waves"), (False, "waves")]
    jobs = [(a, w, g, s) for a in ("DQN", "PPO") for w, g in settings for s in range(3)]
    with ProcessPoolExecutor(4) as pool:
        runs = pd.DataFrame(pool.map(run, jobs))
    runs.round(1).to_csv(RESULTS / "design_checks.csv", index=False)
    print(runs.round(0).to_string())
    print(runs.groupby(["algorithm", "show_week", "augment"])[["train_cost", "validation_cost"]].mean().round(0))
