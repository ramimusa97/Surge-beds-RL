"""Does the conclusion survive other assumptions? Retunes the rule and retrains the agent each time.

Scored on the validation season with one extra week of report delay.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from common import GRIDS, RESULTS, best_params, tuned_rules

from surge_rl import agents
from surge_rl.data import load_traces
from surge_rl.env import Config, Costs
from surge_rl.evaluate import evaluate

SCENARIOS = {
    "Baseline": {},
    "Uncovered patient-day costs 2": {"costs": Costs(uncovered_patient_day=2)},
    "Uncovered patient-day costs 10": {"costs": Costs(uncovered_patient_day=10)},
    "30 base beds": {"base_beds": 30},
    "90 base beds": {"base_beds": 90},
    "Median stay 3.5 days": {"stay_median": 3.5},
    "Median stay 6 days": {"stay_median": 6.0},
    "No training variation": {},
}


def run(job):
    scenario, agent, seed, steps = job
    algorithm, history = agents.AGENTS[agent] if agent != "Trend rule" else (None, 1)
    config = Config(history=history, extra_delay_weeks=1, **SCENARIOS[scenario])
    train, held_out = load_traces("train"), load_traces("validation")
    if algorithm:
        policy = agents.train(algorithm, train, config, steps, seed, best_params(),
                              augment="none" if scenario == "No training variation" else "simple")
    else:
        policy = GRIDS[agent][0](*tuned_rules(train, config, (agent,))[agent])
    runs = evaluate(policy, held_out, config)
    bound = evaluate(None, held_out, config)["cost"].mean()
    print(scenario, agent, seed, round(runs["cost"].mean()), flush=True)
    return runs.assign(scenario=scenario, policy=agent, seed=seed, bound=bound)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", default="PPO, 4 reports")
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    jobs = [(s, "Trend rule", 0, 0) for s in SCENARIOS]
    jobs += [(s, args.agent, seed, args.steps) for s in SCENARIOS for seed in range(args.seeds)]
    with ProcessPoolExecutor(args.workers) as pool:
        runs = pd.concat(pool.map(run, jobs), ignore_index=True)
    runs.round(2).to_csv(RESULTS / "sensitivity_runs.csv", index=False)
    table = runs.groupby(["scenario", "policy"])["cost"].mean().unstack()
    table["agent_saving_pct"] = 100 * (1 - table[args.agent] / table["Trend rule"])
    print(table.round(1).to_string())
