# Surge beds from late reports

Course project for Introduction to Reinforcement Learning.

An agent opens and closes hospital surge beds once a week during flu season. It only sees
published weekly reports, which are at least four days old. The question: does remembering past
reports help an agent beat a well-tuned simple rule, and does that change as reports get later?

The first study trains on two winters, tunes on a third and tests once on a fourth. The second study
tries three improvements (older winters, shorter DQN training, averaging agents) on three held-out
winters, then takes a second look at the test winter.

## Run it (macOS, zsh)

```zsh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m pytest -q
python scripts/design_checks.py
python scripts/tune.py
python scripts/compare.py --split validation
python scripts/significance.py --split validation
python scripts/learning_curves.py
python scripts/sensitivity.py
python scripts/figures.py --split validation

python scripts/compare.py --split test
python scripts/significance.py --split test
python scripts/figures.py --split test
```

The second study needs `results/best_params.json` from the first one, which is stored here:

```zsh
python scripts/winters.py --stage choose
python scripts/winters.py --stage compare --data main --dqn-steps 200000
python scripts/averaging.py
python scripts/second_look.py
python scripts/winters_summary.py
python scripts/figures_v2.py
```

The full set takes about five hours on four processor cores. No GPU is needed. Small differences
from the saved tables are normal on another computer.

Every script writes its tables to `results/`. Trained models go to `models/`.

The written report is in `report/`.

## Layout

| Path | Contents |
| --- | --- |
| `surge_rl/data.py` | Loads admissions, one 26 week trace per state and season, and the older winters |
| `surge_rl/env.py` | Gymnasium environment: states, actions, rewards, dynamics |
| `surge_rl/policies.py` | Fixed, reactive and trend rules |
| `surge_rl/oracle.py` | Perfect foresight bound by dynamic programming |
| `surge_rl/tabular.py` | Tabular Q-learning |
| `surge_rl/evaluate.py` | Scores every policy on the same seasons and random draws |
| `surge_rl/agents.py` | DQN, PPO and recurrent PPO: train, save, load, average |
| `scripts/design_checks.py` | Week number and training variation checks |
| `scripts/tune.py` | Two rounds of hyperparameter search on the validation season |
| `scripts/compare.py` | Main experiment, and the final test |
| `scripts/significance.py` | Paired differences with confidence intervals |
| `scripts/learning_curves.py` | Validation cost during training |
| `scripts/sensitivity.py` | Repeats the main result under other assumptions |
| `scripts/figures.py` | Draws the figures of the first study |
| `scripts/winters.py` | Second study: hold out each of three winters in turn |
| `scripts/averaging.py` | Second study: five averaged agents against single ones |
| `scripts/second_look.py` | Second study: trains the final agent and scores 2025-26 again |
| `scripts/winters_summary.py` | Second study: tables and confidence intervals |
| `scripts/figures_v2.py` | Draws the figures of the second study |
| `data/README.md` | Data sources and known problems |

## Main result

Cost saved against the tuned trend rule, by extra weeks of report delay:

| Agent and winter | 0 | 1 | 2 |
| --- | --- | --- | --- |
| First study: PPO with one report, untouched test on 2025-26 | 11.2% | 10.4% | 9.3% |
| Second study: five averaged DQN agents with four reports, three held-out winters | 7.1% | 12.3% | 17.9% |
| Second study: the same kind of agent, second look at 2025-26 | 12.1% | 13.3% | 23.9% |

Averaging helped. Older winters and shorter DQN training did not help on average. The intervals are in
`results/test_significance.csv` and `results/winters_significance.csv`.

## Rules of the experiment

- First study: train on 2022-23 and 2023-24, tune on 2024-25, score 2025-26 once at the very end.
- Second study: choose with 2022-23, 2023-24 and 2024-25 only. Scoring 2025-26 again is a second look,
  not an untouched test.
- Every policy faces the same seasons and the same random draws.
- Report at least three training seeds per agent.

## Assumptions to test

| Assumption | Value | Basis |
| --- | --- | --- |
| Length of stay | Lognormal, median 4.65 days, sigma 0.9, at most 60 days | Fitted to the medians and quartiles in https://pmc.ncbi.nlm.nih.gov/articles/PMC12152703/ and applied to both diseases |
| Cost of an uncovered patient-day | 5 surge bed-days | Assumed |
| Cost of opening or closing a bed | 1 surge bed-day | Assumed |
| Beds available without surge | 60 per million people | Assumed |
| Time to open beds | One week | Assumed |
