import numpy as np
from gymnasium.utils.env_checker import check_env

from surge_rl import policies
from surge_rl.data import load_traces
from surge_rl.env import ACTIONS, Config, SurgeBedEnv, simulate_census
from surge_rl.evaluate import evaluate

TRACES = load_traces("train")
SMALL = {k: TRACES[k] for k in sorted(TRACES)[:3]}


def test_splits_do_not_overlap():
    years = [{k[1] for k in load_traces(s)} for s in ("train", "validation", "test")]
    assert years == [{2022, 2023}, {2024}, {2025}]
    assert all(len(t) == 26 for t in TRACES.values()) and len(TRACES) == 104


def test_gymnasium_contract():
    check_env(SurgeBedEnv(SMALL), skip_render_check=True)


def test_census_matches_littles_law():
    rng = np.random.default_rng(0)
    census, admitted = simulate_census(np.full(200, 700.0), rng, Config())
    draws = np.minimum(np.ceil(rng.lognormal(np.log(4.65), 0.9, 200_000)), 60)
    assert abs(admitted.mean() / 700 - 1) < 0.02
    assert abs(census.mean() / (100 * draws.mean()) - 1) < 0.02


def test_opening_waits_a_week_and_closing_does_not():
    env = SurgeBedEnv(SMALL)
    env.reset(seed=0)
    up, down = list(ACTIONS).index(60), list(ACTIONS).index(-60)
    assert env.step(up)[4]["surge"] == 0
    assert env.surge == 60
    assert env.step(down)[4]["surge"] == 0


def test_observation_never_uses_unpublished_days():
    env = SurgeBedEnv(SMALL, Config(history=3, extra_delay_weeks=1))
    env.reset(seed=0)
    for _ in range(5):
        env.step(2)
    before = env._observe()
    last_published_day = (env.week - 1) * 7 + 6
    env.census[last_published_day + 1:] = 9999
    env.admitted[env.week:] = 9999
    assert np.array_equal(before, env._observe())
    assert env.decision_days(env.week).start > last_published_day


def test_perfect_foresight_is_a_lower_bound():
    bound = evaluate(None, SMALL, Config(), repeats=2)["cost"].to_numpy()
    for policy in (policies.fixed(0), policies.reactive(1.1), policies.trend(1.1, 1.0)):
        cost = evaluate(policy, SMALL, Config(), repeats=2)["cost"].to_numpy()
        assert (bound <= cost + 1e-6).all()
