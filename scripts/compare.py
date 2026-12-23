"""Main experiment: every agent, with and without memory, at three report delays.

--split validation trains all agents and saves them in models/.
--split test loads the same agents and scores the held-out season. Run it once, at the end.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from common import GRIDS, MODELS, RESULTS, best_params, tuned_rules

from surge_rl import agents, policies
from surge_rl.data import load_traces
from surge_rl.env import Config
from surge_rl.evaluate import evaluate


def run_rules(split, delay):
    config = Config(extra_delay_weeks=delay)
    held_out = load_traces(split)
    frames = [evaluate(None, held_out, config).assign(policy="Perfect foresight"),
              evaluate(policies.fixed(0), held_out, config).assign(policy="No surge beds")]
    settings = []
    for name, best in tuned_rules(load_traces("train"), config).items():
        frames.append(evaluate(GRIDS[name][0](*best), held_out, config).assign(policy=name))
        settings.append({"delay": delay, "rule": name, "settings": " ".join(map(str, best))})
    return pd.concat(frames).assign(delay=delay, seed=0), settings


def run_agent(job):
    name, seed, delay, steps, split = job
    algorithm, history = agents.AGENTS[name]
    config = Config(history=history, extra_delay_weeks=delay)
    path = MODELS / f"{name.replace(', ', '_').replace(' ', '_')}_delay{delay}_seed{seed}"
    if split == "test":
        policy = agents.load(algorithm, path)
    else:
        policy = agents.train(algorithm, load_traces("train"), config, steps, seed, best_params())
        agents.save(policy, path)
    runs = evaluate(policy, load_traces(split), config).assign(policy=name, delay=delay, seed=seed)
    print(name, "delay", delay, "seed", seed, "cost", round(runs["cost"].mean()), flush=True)
    return runs


def summarise(runs):
    per_seed = runs.groupby(["delay", "policy", "seed"])[["cost", "uncovered", "bed_days"]].mean()
    table = per_seed.groupby(["delay", "policy"]).mean()
    table["cost_seed_sd"] = per_seed["cost"].groupby(["delay", "policy"]).std().fillna(0)
    bound = table["cost"].xs("Perfect foresight", level="policy")
    table["gap_pct"] = 100 * (table["cost"] / bound.reindex(table.index, level="delay") - 1)
    return table.sort_values(["delay", "cost"]).round(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    delays = [0, 1, 2]
    jobs = [(a, s, d, args.steps, args.split) for s in range(args.seeds) for d in delays for a in agents.AGENTS]
    with ProcessPoolExecutor(args.workers) as pool:
        rules = [pool.submit(run_rules, args.split, d) for d in delays]
        frames = list(pool.map(run_agent, jobs)) + [r.result()[0] for r in rules]
    settings = [row for r in rules for row in r.result()[1]]
    pd.DataFrame(settings).to_csv(RESULTS / "rule_settings.csv", index=False)
    runs = pd.concat(frames, ignore_index=True)
    runs.round(2).to_csv(RESULTS / f"{args.split}_runs.csv", index=False)
    table = summarise(runs)
    table.to_csv(RESULTS / f"{args.split}_summary.csv")
    print(table.to_string())
