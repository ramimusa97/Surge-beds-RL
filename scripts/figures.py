"""Draw every figure in the report from the saved results."""
import argparse

import matplotlib
import numpy as np
import pandas as pd
from common import MODELS, RESULTS, tuned_rules

from surge_rl import agents, policies
from surge_rl.data import SPLITS, load_traces
from surge_rl.env import ACTIONS, Config, SurgeBedEnv

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#666666"
INK, GRID = "#191919", "#e3e3e3"
installed = {font.name for font in font_manager.fontManager.ttflist}
FONT = next(f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in installed)
plt.rcParams.update({
    "font.family": FONT, "font.size": 10, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})
FIGURES = RESULTS / "figures"


def save(name):
    plt.savefig(FIGURES / f"{name}.png")
    plt.close()


def seasons():
    """Median state and middle half of states, one panel per season."""
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.4), sharey=True, layout="constrained")
    panels = [(split, year) for split in SPLITS for year in SPLITS[split]]
    for ax, (split, year) in zip(axes, panels):
        data = np.array([v for (_, y), v in load_traces(split).items() if y == year])
        low, mid, high = np.percentile(data, [25, 50, 75], axis=0)
        ax.fill_between(range(26), low, high, color=BLUE, alpha=0.2, linewidth=0)
        ax.plot(range(26), mid, color=BLUE, linewidth=2)
        ax.set_title(f"{year}-{(year + 1) % 100}\n{split}")
        ax.set_xticks([0, 13, 25], ["Nov", "Feb", "Apr"])
    axes[0].set_ylim(0)  # after all panels are drawn, because they share the axis
    axes[0].set_ylabel("Admissions per week,\nper million people")
    save("seasons")


def tuning():
    """Every configuration tried, in the short first round and the full length second round."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True, layout="constrained")
    rounds = [pd.read_csv(RESULTS / f"tuning_round{r}.csv") for r in (1, 2)]
    for ax, (algorithm, title) in zip(axes, [("DQN", "DQN, 4 reports"), ("PPO", "PPO, 4 reports"),
                                             ("RPPO", "Recurrent PPO")]):
        for x, runs in enumerate(rounds):
            cost = runs[runs["algorithm"] == algorithm].groupby("params")["cost"].mean().sort_values() / 1000
            spread = x + np.linspace(-0.25, 0.25, len(cost))
            ax.scatter(spread, cost, s=34, color=BLUE, edgecolor="white")
            if x == 1:
                ax.scatter(spread[0], cost.iloc[0], s=60, marker="D", color=ORANGE, edgecolor="white")
        ax.set_title(title)
        ax.set_xticks([0, 1], ["Round 1", "Round 2"])
        ax.set_xlim(-0.5, 1.5)
    axes[0].set_ylabel("Validation cost (thousands)")
    save("tuning")


def learning():
    runs = pd.read_csv(RESULTS / "learning_curves.csv")
    fig, ax = plt.subplots(figsize=(6.2, 3), layout="constrained")
    for name, color in zip(["DQN, 4 reports", "PPO, 4 reports", "Recurrent PPO"], [AQUA, BLUE, ORANGE]):
        table = runs[runs["policy"] == name].pivot(index="steps", columns="seed", values="cost") / 1000
        ax.fill_between(table.index / 1000, table.min(axis=1), table.max(axis=1), color=color, alpha=0.18, linewidth=0)
        ax.plot(table.index / 1000, table.mean(axis=1), color=color, linewidth=2, label=name)
    summary = pd.read_csv(RESULTS / "validation_summary.csv").set_index(["delay", "policy"])
    rule = summary.loc[(1, "Trend rule"), "cost"] / 1000
    ax.axhline(rule, color=GREY, linewidth=1.5, linestyle="--", label="Trend rule")
    ax.set_xlabel("Training steps (thousands)")
    ax.set_ylabel("Validation cost (thousands)")
    ax.legend(ncols=2, fontsize=9)
    save("learning")


def delays(split):
    table = pd.read_csv(RESULTS / f"{split}_summary.csv").set_index(["policy", "delay"])["gap_pct"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3), sharey=True, layout="constrained")
    groups = {"PPO": [("PPO, 1 report", ORANGE), ("PPO, 4 reports", BLUE), ("Recurrent PPO", AQUA)],
              "DQN": [("DQN, 1 report", ORANGE), ("DQN, 4 reports", BLUE)]}
    for ax, (title, lines) in zip(axes, groups.items()):
        for name, color in [("Trend rule", GREY), *lines]:
            ax.plot([0, 1, 2], table[name].loc[[0, 1, 2]], color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", linestyle="--" if name == "Trend rule" else "-", label=name)
        ax.set_title(title)
        ax.set_xticks([0, 1, 2])
        ax.set_xlabel("Extra weeks of report delay")
        ax.legend(fontsize=9, loc="lower right")
    axes[0].set_ylim(0)
    axes[0].set_ylabel("Cost above perfect foresight (%)")
    save(f"delays_{split}")


def rollout(policy, traces, config, key, seed):
    env = SurgeBedEnv(traces, config)
    obs, _ = env.reset(seed=seed, options={"key": key})
    if hasattr(policy, "reset"):
        policy.reset()
    surge, done = [], False
    while not done:
        obs, _, done, _, info = env.step(policy(env, obs))
        surge.append(info["surge"])
    patients = [env.census[env.decision_days(w)].mean() for w in range(env.horizon)]
    return np.array(patients), config.base_beds + np.array(surge)


def main_agent(delay):
    """PPO with one report: the agent with the lowest average validation cost over the three delays."""
    return agents.load("PPO", MODELS / f"PPO_1_report_delay{delay}_seed0")


def example(title="PPO, 1 report", agent=main_agent, history=1, name="example"):
    """The state whose peak is the median one, so the example is not hand picked."""
    traces = load_traces("validation")
    peaks = sorted(traces, key=lambda k: traces[k].max())
    key = peaks[len(peaks) // 2]
    rule = policies.trend(*tuned_rules(load_traces("train"), Config(extra_delay_weeks=2), ("Trend rule",))["Trend rule"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, layout="constrained")
    for ax, panel, policy in [(axes[0], "Trend rule", rule), (axes[1], title, agent(2))]:
        patients, beds = rollout(policy, traces, Config(history=history, extra_delay_weeks=2), key, 0)
        ax.fill_between(range(25), 0, patients, color=GREY, alpha=0.25, linewidth=0, label="Patients")
        ax.step(range(25), beds, where="mid", color=BLUE, linewidth=2, label="Staffed beds")
        ax.set_title(panel)
        ax.set_xlabel("Week of the season")
    axes[0].set_ylabel(f"{key[0]}, per million people")
    axes[0].set_ylim(0)
    axes[1].legend(fontsize=9)
    save(name)


def behaviour(agent=main_agent, history=1, name="behaviour"):
    """Average bed change the agent chooses, by what the last report shows."""
    config = Config(history=history, extra_delay_weeks=1)
    env, policy = SurgeBedEnv(load_traces("validation"), config), agent(1)
    rows = []
    for i, key in enumerate(env.keys):
        obs, _ = env.reset(seed=i, options={"key": key})
        done = False
        while not done:
            admitted, census = env.reports(1)
            action = policy(env, obs)
            landing = np.clip(env.surge + ACTIONS[action], 0, 480) - env.surge
            rows.append((config.base_beds + env.surge - census[0], admitted[0] - census[0], landing))
            obs, _, done, _, _ = env.step(action)
    data = pd.DataFrame(rows, columns=["spare", "wave", "action"])
    spare = pd.cut(data["spare"], [-np.inf, -30, 0, 30, 60, 90, np.inf],
                   labels=["below -30", "-30 to 0", "0 to 30", "30 to 60", "60 to 90", "above 90"])
    wave = pd.cut(data["wave"], [-np.inf, -30, -10, 10, 30, np.inf],
                  labels=["below -30", "-30 to -10", "-10 to 10", "10 to 30", "above 30"])
    grouped = data["action"].groupby([wave, spare], observed=False)
    mean, count = grouped.mean().unstack(), grouped.count().unstack()
    mean = mean.where(count >= 5).iloc[::-1]
    cmap = LinearSegmentedColormap.from_list("d", [ORANGE, "#f0f0f0", BLUE])
    fig, ax = plt.subplots(figsize=(6.4, 3), layout="constrained")
    ax.imshow(mean, cmap=cmap, vmin=-60, vmax=60, aspect="auto")
    for (r, c), value in np.ndenumerate(mean.to_numpy()):
        ax.text(c, r, "" if np.isnan(value) else f"{value:+.0f}", ha="center", va="center", fontsize=10)
    ax.set_xticks(range(mean.shape[1]), mean.columns, fontsize=9)
    ax.set_yticks(range(mean.shape[0]), mean.index, fontsize=9)
    ax.set_xlabel("Open beds minus last reported patients")
    ax.set_ylabel("Weekly admissions minus\npatients in last report")
    ax.grid(False)
    save(name)


def sensitivity():
    runs = pd.read_csv(RESULTS / "sensitivity_runs.csv")
    cost = runs.groupby(["scenario", "policy"])["cost"].mean().unstack()
    saving = (100 * (1 - cost["PPO, 1 report"] / cost["Trend rule"])).loc[runs["scenario"].unique()[::-1]]
    fig, ax = plt.subplots(figsize=(6.4, 3), layout="constrained")
    ax.barh(saving.index, saving, height=0.6, color=BLUE)
    for i, value in enumerate(saving):
        ax.text(max(value, 0) + 0.3, i, f"{value:.1f}%", va="center")
    ax.axvline(0, color=GREY, linewidth=1)
    ax.grid(False)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlabel("Cost saved by PPO with 1 report, compared with the trend rule")
    save("sensitivity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    split = parser.parse_args().split
    FIGURES.mkdir(parents=True, exist_ok=True)
    delays(split)
    if split == "validation":
        for draw in (seasons, tuning, learning, example, behaviour, sensitivity):
            draw()
