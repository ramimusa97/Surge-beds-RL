"""Score policies on the same seasons with the same random draws."""
import numpy as np
import pandas as pd

from .env import SurgeBedEnv
from .oracle import oracle_cost


def evaluate(policy, traces, config, repeats=5):
    """Return one row per season and repeat. `policy=None` scores the perfect foresight bound."""
    env = SurgeBedEnv(traces, config)
    rows = []
    for i, key in enumerate(env.keys):
        for r in range(repeats):
            obs, _ = env.reset(seed=10_000 + 100 * i + r, options={"key": key})
            row = {"state": key[0], "year": key[1], "repeat": r, "cost": 0.0, "uncovered": 0.0, "bed_days": 0.0}
            if policy is None:
                row.update(cost=oracle_cost(env), uncovered=np.nan, bed_days=np.nan)
            else:
                if hasattr(policy, "reset"):  # clears the memory of recurrent agents
                    policy.reset()
                done = False
                while not done:
                    obs, _, done, _, info = env.step(policy(env, obs))
                    for name in ("cost", "uncovered", "bed_days"):
                        row[name] += info[name]
            rows.append(row)
    return pd.DataFrame(rows)
