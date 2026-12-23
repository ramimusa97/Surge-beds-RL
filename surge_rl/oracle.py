"""Dynamic programming with perfect foresight: the lowest cost any policy could reach."""
import numpy as np

from .env import ACTIONS, MAX_SURGE, week_cost

LEVELS = np.arange(0, MAX_SURGE + 1, 30)


def oracle_cost(env):
    """Solve the season that `env` has just been reset to, by backward induction."""
    value = np.zeros(len(LEVELS))
    for week in reversed(range(env.horizon)):
        census = env.census[env.decision_days(week)]
        new = np.empty(len(LEVELS))
        for i, level in enumerate(LEVELS):
            options = []
            for delta in ACTIONS:
                target = int(np.clip(level + delta, 0, MAX_SURGE))
                cost = week_cost(census, min(level, target), target - level, env.config)
                options.append(cost + value[target // 30])
            new[i] = min(options)
        value = new
    return value[0]
