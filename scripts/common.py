"""Shared helpers for the experiment scripts."""
import itertools
import json
from pathlib import Path

import numpy as np

from surge_rl import policies
from surge_rl.agents import DEFAULTS
from surge_rl.evaluate import evaluate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
MARGINS = np.round(np.arange(0.9, 2.01, 0.1), 2).tolist()
GRIDS = {
    "Fixed beds": (policies.fixed, [(b,) for b in range(0, 241, 30)]),
    "Reactive rule": (policies.reactive, [(m,) for m in MARGINS]),
    "Trend rule": (policies.trend, list(itertools.product(MARGINS, (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)))),
}


def best_params():
    path = RESULTS / "best_params.json"
    return json.loads(path.read_text()) if path.exists() else DEFAULTS


def tuned_rules(train, config, names=tuple(GRIDS)):
    """Pick each rule's settings on the training seasons only."""
    def score(policy):
        return evaluate(policy, train, config, repeats=2)["cost"].mean()

    return {name: policies.tune(*GRIDS[name], score) for name in names}
