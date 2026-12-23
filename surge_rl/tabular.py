"""Tabular Q-learning on a coarse view of the observation."""
import numpy as np

GAP_EDGES = np.arange(-105, 226, 30)  # reported patients minus open beds
TREND_EDGES = np.array([-20, -5, 5, 20, 50])  # change in weekly admissions


def cell(env):
    """Map the visible information to a table index."""
    admitted, census = env.reports(2)
    gap = census[0] - env.config.base_beds - env.surge
    return np.digitize(gap, GAP_EDGES), np.digitize(admitted[0] - admitted[1], TREND_EDGES), min(env.surge // 60, 4)


def train(env, episodes, seed, gamma=0.99, eps_end=0.05):
    """Epsilon-greedy Q-learning with a step size that shrinks with the visit count."""
    rng = np.random.default_rng(seed)
    q = np.zeros((len(GAP_EDGES) + 1, len(TREND_EDGES) + 1, 5, env.action_space.n))
    visits = np.zeros_like(q)
    env.reset(seed=seed)
    for episode in range(episodes):
        env.reset()
        eps = max(eps_end, 1 - episode / (0.5 * episodes))
        state, done = cell(env), False
        while not done:
            action = rng.integers(q.shape[-1]) if rng.random() < eps else int(q[state].argmax())
            _, reward, done, _, _ = env.step(action)
            after = cell(env)
            goal = reward + (0 if done else gamma * q[after].max())
            visits[state][action] += 1
            q[state][action] += (goal - q[state][action]) / visits[state][action] ** 0.7
            state = after
    return q


def greedy(q):
    return lambda env, obs: int(q[cell(env)].argmax())
