"""Validation cost during training, with one extra week of report delay."""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from common import RESULTS, best_params
from stable_baselines3.common.callbacks import BaseCallback

from surge_rl import agents
from surge_rl.data import load_traces
from surge_rl.env import Config
from surge_rl.evaluate import evaluate

STEPS, EVERY = 200_000, 20_000


class Curve(BaseCallback):
    def __init__(self, traces, config):
        super().__init__()
        self.traces, self.config, self.rows = traces, config, []

    def _on_step(self):
        if self.num_timesteps >= EVERY * (len(self.rows) + 1):
            cost = evaluate(agents.ModelPolicy(self.model), self.traces, self.config, repeats=1)["cost"].mean()
            self.rows.append({"steps": self.num_timesteps, "cost": cost})
        return True


def run(job):
    name, seed = job
    algorithm, history = agents.AGENTS[name]
    config = Config(history=history, extra_delay_weeks=1)
    curve = Curve(load_traces("validation"), config)
    agents.train(algorithm, load_traces("train"), config, STEPS, seed, best_params(), callback=curve)
    return pd.DataFrame(curve.rows).assign(policy=name, seed=seed)


if __name__ == "__main__":
    jobs = [(name, seed) for name in ("DQN, 4 reports", "PPO, 4 reports", "Recurrent PPO") for seed in range(3)]
    with ProcessPoolExecutor(4) as pool:
        pd.concat(pool.map(run, jobs)).to_csv(RESULTS / "learning_curves.csv", index=False)
