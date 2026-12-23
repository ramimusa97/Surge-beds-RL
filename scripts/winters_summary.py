"""Tables and intervals for the leave one winter out tests and the second look."""
import numpy as np
import pandas as pd
from common import MODELS, RESULTS

DELAYS, STORE = (0, 1, 2), MODELS / "winters"


def saving(a, b, rng):
    """Percent saved by a over b, with an interval from resampling states within each winter."""
    a, b = a.align(b)
    winters = a.index.get_level_values("year")
    x, y = a.to_numpy(), b.to_numpy()
    groups = [np.flatnonzero(winters == w) for w in winters.unique()]
    draws = []
    for _ in range(5_000):
        pick = np.concatenate([rng.choice(g, len(g)) for g in groups])
        draws.append(100 * (1 - x[pick].mean() / y[pick].mean()))
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"saving_pct": 100 * (1 - x.mean() / y.mean()), "low": low, "high": high}


def by_state(runs):
    return runs.groupby(["delay", "policy", "year", "state"])["cost"].mean()


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    choose = pd.read_csv(RESULTS / "winters_choose.csv")
    compare = pd.read_csv(RESULTS / "winters_compare.csv")
    averaged = pd.concat(pd.read_csv(f) for f in sorted(STORE.glob("*_averaged_*.csv")))
    rule = choose[(choose["policy"] == "Trend rule") & (choose["data"] == "main")]
    runs = pd.concat([compare, averaged, rule], ignore_index=True)
    runs.groupby(["policy", "delay", "year"])["cost"].mean().unstack().round(0).to_csv(RESULTS / "winters_costs.csv")

    rows = []
    cost = by_state(runs)
    pairs = [(f"{n}, averaged", "Trend rule") for n in compare["policy"].unique()]
    pairs += [("DQN, 4 reports", "DQN, 1 report"), ("PPO, 4 reports", "PPO, 1 report"),
              ("Recurrent PPO", "PPO, 1 report"), ("DQN, 4 reports, averaged", "Recurrent PPO, averaged")]
    for a, b in pairs:
        for delay in DELAYS:
            rows.append({"test": "three winters", "policy": a, "compared_with": b, "delay": delay,
                         **saving(cost[delay, a], cost[delay, b], rng)})
    for policy, column, a, b in [("PPO, 1 report", "data", "main + flu", "main"),
                                 ("PPO, 1 report", "data", "main + flu + covid", "main"),
                                 ("DQN, 4 reports", "steps", 60_000, 200_000)]:
        part = choose[choose["policy"] == policy]
        pick = {v: by_state(part[(part[column] == v) & part["seed"].isin(range(10, 13 if column == "steps" else 15))])
                for v in (a, b)}
        for delay in DELAYS:
            rows.append({"test": "three winters", "policy": f"{policy}, {a}", "compared_with": b, "delay": delay,
                         **saving(pick[a][delay, policy], pick[b][delay, policy], rng)})
    look = by_state(pd.read_csv(RESULTS / "second_look_runs.csv"))
    for name in ("DQN, 4 reports", "Recurrent PPO", "PPO, 1 report"):
        for a, b in ((f"{name}, averaged", "Trend rule"), (f"{name}, averaged", name)):
            for delay in DELAYS:
                rows.append({"test": "2025-26 second look", "policy": a, "compared_with": b, "delay": delay,
                             **saving(look[delay, a], look[delay, b], rng)})
    table = pd.DataFrame(rows).round(1)
    table.to_csv(RESULTS / "winters_significance.csv", index=False)
    print(table.to_string(index=False))
