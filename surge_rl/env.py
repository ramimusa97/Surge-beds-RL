"""Gymnasium environment: open and close surge beds using late weekly reports.

One region of one million people, one flu season, one decision a week.

Timing. Data weeks end on Saturday and are published the next Wednesday, which is when the
planner decides. Closing beds works at once. Opening beds takes one week.

The admissions come from real seasons and do not react to the action. Replaying them is
therefore a fair test of any policy.
"""
from dataclasses import dataclass

import gymnasium as gym
import numpy as np

ACTIONS = np.array([-60, -30, 0, 30, 60])  # change in surge beds
MAX_SURGE = 480
REPORT_LAG_DAYS = 4  # Saturday to Wednesday
WARMUP_DAYS = 60
SCALE = 200.0  # keeps observations near 1
REWARD_SCALE = 1000.0


@dataclass(frozen=True)
class Costs:
    """Assumed cost weights, in units of one staffed surge bed for one day."""

    bed_day: float = 1.0
    uncovered_patient_day: float = 5.0
    change_per_bed: float = 1.0


@dataclass(frozen=True)
class Config:
    base_beds: int = 60
    extra_delay_weeks: int = 0  # added on top of the four day publication lag
    history: int = 1  # number of past reports in the observation
    show_week: bool = True  # whether the agent sees the week number
    stay_median: float = 4.65  # days, middle of the two medians in the README source
    stay_sigma: float = 0.9
    costs: Costs = Costs()


def simulate_census(weekly, rng, config):
    """Draw daily arrivals and stays. Return patients in hospital on each day.

    Day 0 is the Sunday that starts the first data week.
    """
    days = len(weekly) * 7
    daily_rate = np.concatenate([np.full(WARMUP_DAYS, weekly[0] / 7), np.repeat(weekly / 7, 7)])
    arrivals = rng.poisson(daily_rate)
    start = np.repeat(np.arange(len(daily_rate)), arrivals)
    stay = np.ceil(rng.lognormal(np.log(config.stay_median), config.stay_sigma, len(start)))
    end = np.minimum(start + np.minimum(stay, WARMUP_DAYS).astype(int), len(daily_rate))
    change = np.bincount(start, minlength=len(daily_rate) + 1) - np.bincount(end, minlength=len(daily_rate) + 1)
    census = np.cumsum(change)[WARMUP_DAYS:WARMUP_DAYS + days]
    admitted = arrivals[WARMUP_DAYS:].reshape(-1, 7).sum(axis=1)
    return census, admitted


def week_cost(census_week, surge, change, config):
    """Cost of one decision week, before reward scaling."""
    c = config.costs
    uncovered = np.maximum(census_week - config.base_beds - surge, 0).sum()
    return c.bed_day * 7 * surge + c.uncovered_patient_day * uncovered + c.change_per_bed * abs(change)


class SurgeBedEnv(gym.Env):
    """Observation: recent reports of admissions and census, open surge beds, week number."""

    metadata = {"render_modes": []}

    def __init__(self, traces, config=Config(), augment="none"):
        self.traces = traces
        self.keys = sorted(traces)
        self.config = config
        self.augment = augment
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.observation_space = gym.spaces.Box(0.0, np.inf, (2 * config.history + 1 + config.show_week,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        key = (options or {}).get("key") or self.keys[self.np_random.integers(len(self.keys))]
        weekly = self.traces[key]
        if self.augment != "none":
            weekly = self._vary(weekly)
        self.census, self.admitted = simulate_census(weekly, self.np_random, self.config)
        self.horizon = len(weekly) - 1  # the last decision still needs seven days of data
        self.week = 0
        self.surge = 0
        self.arriving = 0
        return self._observe(), {"key": key}

    def _vary(self, weekly):
        """Make a new season from real ones, so the agent cannot learn two calendars by heart.

        "simple" moves the season by up to four weeks and rescales it. "waves" allows larger moves
        and, half of the time, adds the season of another state as a second wave.
        """
        rng = self.np_random

        def moved(trace, limit):
            weeks = np.arange(len(trace)) + rng.integers(-limit, limit + 1)
            return trace[np.clip(weeks, 0, len(trace) - 1)]

        if self.augment == "simple":
            weekly = moved(weekly, 4)
        else:
            weekly = moved(weekly, 6)
            if rng.random() < 0.5:
                other = self.traces[self.keys[rng.integers(len(self.keys))]]
                weekly = 0.6 * weekly + rng.uniform(0.3, 1.0) * moved(other, 10)
        return weekly * rng.uniform(0.6, 1.8)

    def decision_days(self, week):
        """The seven days governed by the decision taken in this week."""
        start = (week + 1) * 7 + REPORT_LAG_DAYS - 1
        return slice(start, start + 7)

    def reports(self, count):
        """Last `count` published (admissions, census) pairs, newest first."""
        weeks = np.maximum(self.week - self.config.extra_delay_weeks - np.arange(count), 0)
        return self.admitted[weeks], self.census[weeks * 7 + 6]

    def _observe(self):
        admitted, census = self.reports(self.config.history)
        parts = [admitted / SCALE, census / SCALE, [self.surge / SCALE]]
        if self.config.show_week:
            parts.append([self.week / 25])
        return np.concatenate(parts).astype(np.float32)

    def step(self, action):
        target = int(np.clip(self.surge + ACTIONS[action], 0, MAX_SURGE))
        change = target - self.surge
        self.surge = min(self.surge, target)  # closing is immediate
        census_week = self.census[self.decision_days(self.week)]
        cost = week_cost(census_week, self.surge, change, self.config)
        uncovered = np.maximum(census_week - self.config.base_beds - self.surge, 0).sum()
        info = {"cost": cost, "uncovered": uncovered, "bed_days": 7 * self.surge, "surge": self.surge,
                "census": census_week.mean()}
        self.surge = target  # opened beds are ready for the next decision
        self.week += 1
        done = self.week >= self.horizon
        return self._observe(), -cost / REWARD_SCALE, done, False, info
