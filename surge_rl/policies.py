"""Simple rules that any learned agent has to beat. Each policy maps the environment to an action."""
import numpy as np

from .env import ACTIONS, MAX_SURGE


def toward(env, target):
    """Pick the action that lands closest to a wanted number of surge beds."""
    landing = np.clip(env.surge + ACTIONS, 0, MAX_SURGE)
    # The tiny second term picks the smallest change when two actions tie.
    return int(np.argmin(np.abs(landing - target) + 1e-6 * np.abs(ACTIONS)))


def fixed(beds):
    """Hold the same number of surge beds all season."""
    return lambda env, obs: toward(env, beds)


def reactive(margin):
    """Cover the last reported census times a safety margin."""
    def act(env, obs):
        _, census = env.reports(1)
        return toward(env, margin * census[0] - env.config.base_beds)
    return act


def trend(margin, weight):
    """Reactive rule plus the latest weekly change in admissions."""
    def act(env, obs):
        admitted, census = env.reports(2)
        expected = census[0] + weight * (admitted[0] - admitted[1])
        return toward(env, margin * expected - env.config.base_beds)
    return act


def tune(make, grid, score):
    """Return the grid point with the lowest score."""
    return min(grid, key=lambda params: score(make(*params)))
