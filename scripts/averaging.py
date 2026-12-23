"""Do five averaged agents beat a typical single one? Uses the agents saved by winters.py."""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from common import RESULTS
from winters import STORE, WINTERS, file_name

from surge_rl import agents
from surge_rl.data import load_winters
from surge_rl.env import Config
from surge_rl.evaluate import evaluate

SEEDS = range(10, 15)


def run(job):
    name, winter, delay = job
    algorithm, history = agents.AGENTS[name]
    parts = [STORE / file_name(name, "main", 200_000, winter, f"delay{delay}", f"seed{s}") for s in SEEDS]
    policy = agents.AveragedPolicy([agents.load(algorithm, p) for p in parts])
    config = Config(history=history, extra_delay_weeks=delay)
    single = pd.concat(pd.read_csv(p.with_suffix(".csv")) for p in parts)["cost"]
    seeds = [pd.read_csv(p.with_suffix(".csv"))["cost"].mean() for p in parts]
    runs = evaluate(policy, load_winters([winter]), config)
    runs.assign(policy=f"{name}, averaged", delay=delay, seed=0).to_csv(
        STORE / (file_name(name, "averaged", winter, f"delay{delay}") + ".csv"), index=False)
    return {"policy": name, "winter": winter, "delay": delay, "single_mean": single.mean(),
            "single_best": min(seeds), "single_worst": max(seeds), "averaged": runs["cost"].mean()}


if __name__ == "__main__":
    names = ("PPO, 1 report", "PPO, 4 reports", "Recurrent PPO", "DQN, 1 report", "DQN, 4 reports")
    with ProcessPoolExecutor(4) as pool:
        table = pd.DataFrame(pool.map(run, [(n, w, d) for n in names for w in WINTERS for d in (0, 1, 2)]))
    table["saving_pct"] = 100 * (1 - table["averaged"] / table["single_mean"])
    table.round(1).to_csv(RESULTS / "averaging.csv", index=False)
    print(table.round(1).to_string())
    print(table.groupby("policy")[["single_mean", "averaged"]].mean().round(0))
