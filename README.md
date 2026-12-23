# Surge beds from late reports

Course project for Introduction to Reinforcement Learning.

An agent opens and closes hospital surge beds once a week during flu season. It only sees
published weekly reports, which are at least four days old. The question: does remembering past
reports help an agent beat a well-tuned simple rule, and does that change as reports get later?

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

The full set takes about three hours on four processor cores. No GPU is needed. Small differences
from the saved tables are normal on another computer.

Every script writes its tables to `results/`. Trained models go to `models/`.

The written report is in `report/`.

## Layout

| Path | Contents |
| --- | --- |
| `surge_rl/data.py` | Loads admissions, one 26 week trace per state and season |
| `surge_rl/env.py` | Gymnasium environment: states, actions, rewards, dynamics |
| `surge_rl/policies.py` | Fixed, reactive and trend rules |
| `surge_rl/oracle.py` | Perfect foresight bound by dynamic programming |
| `surge_rl/tabular.py` | Tabular Q-learning |
| `surge_rl/evaluate.py` | Scores every policy on the same seasons and random draws |
| `surge_rl/agents.py` | DQN, PPO and recurrent PPO: train, save, load |
| `scripts/design_checks.py` | Week number and training variation checks |
| `scripts/tune.py` | Two rounds of hyperparameter search on the validation season |
| `scripts/compare.py` | Main experiment, and the final test |
| `scripts/significance.py` | Paired differences with confidence intervals |
| `scripts/learning_curves.py` | Validation cost during training |
| `scripts/sensitivity.py` | Repeats the main result under other assumptions |
| `scripts/figures.py` | Draws the figures in the report |
| `data/README.md` | Data sources and known problems |

## Main result

The agent chosen before the final test is PPO with one report, because it has the lowest average
validation cost over the three delays. See `results/validation_significance.csv` and
`results/test_significance.csv`.

## Rules of the experiment

- Train on 2022-23 and 2023-24. Tune on 2024-25. Score 2025-26 once, at the very end.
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
