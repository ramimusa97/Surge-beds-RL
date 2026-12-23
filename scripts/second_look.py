"""Second look at 2025-26 with the second version.

The first version already scored this winter, so this is no longer an untouched test. The choice of
the main agent (DQN with four reports, five agents averaged) was made and committed before running
this script, from the three winters in winters.py and averaging.py. The other two agents are shown
for comparison. Everything is trained on the winters 2022-23, 2023-24 and 2024-25.
"""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from common import MODELS, RESULTS, tuned_rules
from winters import WINTERS, file_name, fit

from surge_rl import agents
from surge_rl.data import load_winters
from surge_rl.env import Config
from surge_rl.evaluate import evaluate

NAMES = ("DQN, 4 reports", "Recurrent PPO", "PPO, 1 report")
SEEDS = range(20, 25)


def path(name, delay, seed):
    return MODELS / "final" / file_name(name, f"delay{delay}", f"seed{seed}")


def train(job):
    name, delay, seed = job
    if not (path(*job).with_suffix(".zip")).exists():
        config = Config(history=agents.AGENTS[name][1], extra_delay_weeks=delay)
        agents.save(fit(name, load_winters(WINTERS), config, seed, 200_000), path(*job))
        print("trained", *job, flush=True)


def score(job):
    name, delay = job
    unseen = load_winters([2025])
    if name == "Perfect foresight":
        return evaluate(None, unseen, Config()).assign(policy=name, delay=delay, seed=0)
    if name == "Trend rule":
        config = Config(extra_delay_weeks=delay)
        rule = tuned_rules(load_winters(WINTERS), config, (name,))[name]
        from surge_rl.policies import trend
        return evaluate(trend(*rule), unseen, config).assign(policy=name, delay=delay, seed=0)
    algorithm, history = agents.AGENTS[name]
    config = Config(history=history, extra_delay_weeks=delay)
    members = [agents.load(algorithm, path(name, delay, s)) for s in SEEDS]
    frames = [evaluate(m, unseen, config).assign(policy=name, seed=s) for m, s in zip(members, SEEDS)]
    frames.append(evaluate(agents.AveragedPolicy(members), unseen, config).assign(policy=f"{name}, averaged", seed=0))
    return pd.concat(frames).assign(delay=delay)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(train, [(n, d, s) for s in SEEDS for n in NAMES for d in (0, 1, 2)]))
        runs = pd.concat(pool.map(score, [(n, d) for n in ("Perfect foresight", "Trend rule", *NAMES) for d in (0, 1, 2)]))
    runs.round(2).to_csv(RESULTS / "second_look_runs.csv", index=False)
    print(runs.groupby(["policy", "delay"])["cost"].mean().unstack().round(0).to_string())
