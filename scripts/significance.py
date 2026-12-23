"""Paired differences between policies, with confidence intervals from resampling whole states."""
import argparse

import numpy as np
import pandas as pd
from common import RESULTS

PAIRS = [("PPO, 4 reports", "Trend rule"), ("PPO, 1 report", "Trend rule"), ("DQN, 4 reports", "Trend rule"),
         ("DQN, 1 report", "Trend rule"), ("Recurrent PPO", "Trend rule"),
         ("PPO, 4 reports", "PPO, 1 report"), ("DQN, 4 reports", "DQN, 1 report"),
         ("Recurrent PPO", "PPO, 1 report"), ("PPO, 4 reports", "DQN, 4 reports")]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    split = parser.parse_args().split
    runs = pd.read_csv(RESULTS / f"{split}_runs.csv")
    # Average over random draws and training seeds, so each state counts once.
    cost = runs.groupby(["delay", "policy", "state"])["cost"].mean().unstack("state")
    rng = np.random.default_rng(0)
    rows = []
    for delay in sorted(runs["delay"].unique()):
        for a, b in PAIRS:
            x, y = cost.loc[(delay, a)].to_numpy(), cost.loc[(delay, b)].to_numpy()
            pick = rng.integers(len(x), size=(10_000, len(x)))
            draws = 100 * (1 - x[pick].mean(axis=1) / y[pick].mean(axis=1))
            low, high = np.percentile(draws, [2.5, 97.5])
            rows.append({"delay": delay, "policy": a, "compared_with": b, "saving_pct": 100 * (1 - x.mean() / y.mean()),
                         "low": low, "high": high, "states_won": int((x < y).sum()), "states": len(x)})
    table = pd.DataFrame(rows).round(1)
    table.to_csv(RESULTS / f"{split}_significance.csv", index=False)
    print(table.to_string(index=False))
