"""Second version: leave one winter out.

Each of the winters 2022-23, 2023-24 and 2024-25 is held out in turn. Policies are built from the
other two, with or without older winters, and scored on the winter they have not seen. This gives
three unseen winters to choose from instead of one. The 2025-26 season is never used here.

--stage choose    which older winters help PPO, and does shorter training help DQN
--stage compare   all agents with the chosen data and training length
Finished runs are kept in models/winters, so an interrupted stage continues where it stopped.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from common import GRIDS, MODELS, RESULTS, best_params, tuned_rules

from surge_rl import agents
from surge_rl.data import load_older, load_winters
from surge_rl.env import Config
from surge_rl.evaluate import evaluate

WINTERS = (2022, 2023, 2024)
SOURCES = {"main": (), "main + flu": ("flu",), "main + flu + covid": ("flu", "covid")}
STORE = MODELS / "winters"


def training_data(winters, data):
    main = load_winters(winters)
    older = load_older(SOURCES[data], reference=main) if SOURCES[data] else {}
    return {**main, **older}


def fit(name, traces, config, seed, steps):
    """Train with the tuned settings. A shorter DQN run explores for as many steps as the full one."""
    params = best_params()
    params["DQN"]["exploration_fraction"] = min(1.0, params["DQN"]["exploration_fraction"] * 200_000 / steps)
    return agents.train(agents.AGENTS[name][0], traces, config, steps, seed, params)


def file_name(*parts):
    return "_".join(str(p) for p in parts).replace(", ", "_").replace(" + ", "+").replace(" ", "_")


def run(job):
    name, data, steps, winter, delay, seed = job
    path = STORE / file_name(name, data, steps, winter, f"delay{delay}", f"seed{seed}")
    table = path.with_suffix(".csv")
    if table.exists():
        return pd.read_csv(table)
    traces = training_data([w for w in WINTERS if w != winter], data)
    unseen = load_winters([winter])
    history = 1 if name in GRIDS else agents.AGENTS[name][1]
    config = Config(history=history, extra_delay_weeks=delay)
    if name in GRIDS:
        policy = GRIDS[name][0](*tuned_rules(traces, config, (name,))[name])
    else:
        policy = fit(name, traces, config, seed, steps)
    STORE.mkdir(parents=True, exist_ok=True)
    if name not in GRIDS:
        agents.save(policy, path)
    runs = evaluate(policy, unseen, config).assign(policy=name, data=data, steps=steps, delay=delay, seed=seed)
    runs.to_csv(table, index=False)
    print(*job, round(runs["cost"].mean()), flush=True)
    return runs


def jobs_for(stage, data, dqn_steps):
    folds = [(w, d, s) for s in range(10, 15) for w in WINTERS for d in (0, 1, 2)]
    if stage == "choose":
        jobs = [("Trend rule", x, 0, w, d, 0) for x in SOURCES for w in WINTERS for d in (0, 1, 2)]
        jobs += [("PPO, 1 report", x, 200_000, *f) for f in folds for x in SOURCES]
        return jobs + [("DQN, 4 reports", "main", n, *f) for f in folds for n in (60_000, 200_000) if f[2] < 13]
    names = ["PPO, 1 report", "PPO, 4 reports", "Recurrent PPO", "DQN, 1 report", "DQN, 4 reports"]
    return [(n, data, dqn_steps if n.startswith("DQN") else 200_000, *f) for f in folds for n in names]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["choose", "compare"], required=True)
    parser.add_argument("--data", choices=list(SOURCES), default="main")
    parser.add_argument("--dqn-steps", type=int, default=60_000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        runs = pd.concat(pool.map(run, jobs_for(args.stage, args.data, args.dqn_steps)), ignore_index=True)
    runs.round(2).to_csv(RESULTS / f"winters_{args.stage}.csv", index=False)
    print(runs.groupby(["policy", "data", "steps", "delay", "year"])["cost"].mean().unstack().round(0).to_string())
