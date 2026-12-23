"""Build, train, save and load the learning agents."""
from pathlib import Path

import numpy as np

from . import tabular
from .env import SurgeBedEnv

# Starting values. scripts/tune.py writes better ones to results/best_params.json.
DEFAULTS = {
    "DQN": {"learning_rate": 5e-4, "width": 64, "gamma": 0.99, "exploration_fraction": 0.4,
            "target_update_interval": 1_000},
    "PPO": {"learning_rate": 3e-4, "width": 64, "gamma": 0.99, "ent_coef": 0.005, "gae_lambda": 0.95},
    "RPPO": {"learning_rate": 1e-3, "width": 64, "gamma": 0.99, "ent_coef": 0.005, "gae_lambda": 0.95},
}

# name: (algorithm, number of reports the agent sees)
AGENTS = {
    "Q-learning": ("Q", 1),
    "DQN, 1 report": ("DQN", 1),
    "DQN, 4 reports": ("DQN", 4),
    "PPO, 1 report": ("PPO", 1),
    "PPO, 4 reports": ("PPO", 4),
    "Recurrent PPO": ("RPPO", 1),
}


class ModelPolicy:
    """Wrap a trained network so that evaluate() can call it. Carries the recurrent state."""

    def __init__(self, model):
        self.model = model
        self.reset()

    def reset(self):
        self.state, self.start = None, np.ones(1, dtype=bool)

    def __call__(self, env, obs):
        action, self.state = self.model.predict(obs, state=self.state, episode_start=self.start, deterministic=True)
        self.start = np.zeros(1, dtype=bool)
        return int(action)


class TablePolicy:
    def __init__(self, q):
        self.q = q

    def reset(self):
        pass

    def __call__(self, env, obs):
        return int(self.q[tabular.cell(env)].argmax())


class AveragedPolicy:
    """Combine agents trained with different seeds.

    PPO agents are averaged by their action probabilities, DQN agents by their action values.
    Recurrent agents each keep their own memory.
    """

    def __init__(self, members):
        self.models = [m.model for m in members]
        self.reset()

    def reset(self):
        self.memory, self.start = [None] * len(self.models), True

    def _scores(self, i, batch):
        import torch

        model = self.models[i]
        if hasattr(model, "q_net"):
            return model.q_net(batch)[0]
        if not hasattr(model.policy, "lstm_actor"):
            return model.policy.get_distribution(batch).distribution.probs[0]
        if self.memory[i] is None:
            shape = (model.policy.lstm_actor.num_layers, 1, model.policy.lstm_actor.hidden_size)
            self.memory[i] = (torch.zeros(shape), torch.zeros(shape))
        starts = torch.tensor([float(self.start)])
        distribution, self.memory[i] = model.policy.get_distribution(batch, self.memory[i], starts)
        return distribution.distribution.probs[0]

    def __call__(self, env, obs):
        import torch

        with torch.no_grad():
            batch = torch.as_tensor(obs[None])
            total = sum(self._scores(i, batch) for i in range(len(self.models)))
        self.start = False
        return int(total.argmax())


def train(algorithm, traces, config, steps, seed, params=None, augment="simple", callback=None):
    """Train one agent and return it as a policy."""
    if algorithm == "Q":
        return TablePolicy(tabular.train(SurgeBedEnv(traces, config, augment), steps // 25, seed))

    import torch
    from sb3_contrib import RecurrentPPO
    from stable_baselines3 import DQN, PPO
    from stable_baselines3.common.env_util import make_vec_env

    torch.set_num_threads(1)
    p = dict((params or DEFAULTS)[algorithm])
    width = p.pop("width")
    if p.pop("lr_decay", False):  # shrink the learning rate linearly to zero
        first = p["learning_rate"]
        p["learning_rate"] = lambda remaining: first * remaining
    n_envs = 4 if algorithm == "DQN" else 10
    env = make_vec_env(lambda: SurgeBedEnv(traces, config, augment), n_envs=n_envs, seed=seed)
    shared = dict(seed=seed, device="cpu", policy_kwargs={"net_arch": [width, width]}, **p)
    if algorithm == "DQN":
        # The target network interval is counted in environment steps by this library.
        model = DQN("MlpPolicy", env, buffer_size=100_000, learning_starts=2_000, batch_size=64,
                    train_freq=1, gradient_steps=1, exploration_final_eps=0.05, **shared)
    elif algorithm == "PPO":
        model = PPO("MlpPolicy", env, n_steps=200, batch_size=100, n_epochs=10, **shared)
    else:
        shared["policy_kwargs"]["lstm_hidden_size"] = 64
        model = RecurrentPPO("MlpLstmPolicy", env, n_steps=200, batch_size=500, n_epochs=10, **shared)
    model.learn(steps, callback=callback)
    return ModelPolicy(model)


def save(policy, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(policy, TablePolicy):
        np.save(path.with_suffix(".npy"), policy.q)
    else:
        policy.model.save(path.with_suffix(".zip"))


def load(algorithm, path):
    path = Path(path)
    if algorithm == "Q":
        return TablePolicy(np.load(path.with_suffix(".npy")))
    import torch
    from sb3_contrib import RecurrentPPO
    from stable_baselines3 import DQN, PPO

    torch.set_num_threads(1)  # one thread per worker, or the workers slow each other down
    cls = {"DQN": DQN, "PPO": PPO, "RPPO": RecurrentPPO}[algorithm]
    return ModelPolicy(cls.load(path.with_suffix(".zip"), device="cpu"))
