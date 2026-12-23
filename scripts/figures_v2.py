"""Draw the figures of the second study from the saved results and agents."""
import numpy as np
import pandas as pd
from common import RESULTS
from figures import BLUE, GREY, ORANGE, behaviour, example, plt, save
from winters import STORE, file_name

from surge_rl import agents

LABELS = {2022: "2022-23", 2023: "2023-24", 2024: "2024-25"}


def older_winters():
    """Cost saved by adding older winters, for each unseen winter."""
    runs = pd.read_csv(RESULTS / "winters_choose.csv")
    cost = runs[runs["policy"] == "PPO, 1 report"].groupby(["data", "year"])["cost"].mean().unstack()
    fig, ax = plt.subplots(figsize=(6.2, 2.9), layout="constrained")
    for i, (data, color) in enumerate([("main + flu", BLUE), ("main + flu + covid", ORANGE)]):
        saving = 100 * (1 - cost.loc[data] / cost.loc["main"])
        x = np.arange(3) + (i - 0.5) * 0.36
        ax.bar(x, saving, width=0.33, color=color, label=["Ten flu winters added", "Flu and COVID-19 winters added"][i])
        for xi, value in zip(x, saving):
            ax.text(xi, value + (0.2 if value >= 0 else -0.2), f"{value:+.1f}%", ha="center",
                    va="bottom" if value >= 0 else "top", fontsize=9)
    ax.axhline(0, color=GREY, linewidth=1)
    ax.set_xticks(range(3), [LABELS[y] for y in cost.columns])
    ax.set_xlabel("Winter that the agent did not train on")
    ax.set_ylabel("Cost saved (%)")
    ax.margins(y=0.2)
    ax.legend(fontsize=9, loc="upper left")
    save("older_winters")


def averaged_agent(delay):
    """The final kind of agent, trained without the 2024-25 winter that the figures show."""
    paths = [STORE / file_name("DQN, 4 reports", "main", 200_000, 2024, f"delay{delay}", f"seed{s}")
             for s in range(10, 15)]
    return agents.AveragedPolicy([agents.load("DQN", p) for p in paths])


def second_look():
    """Both main agents on 2025-26. The second one was scored after the first result was known."""
    first = pd.read_csv(RESULTS / "test_runs.csv").groupby(["policy", "delay"])["cost"].mean()
    second = pd.read_csv(RESULTS / "second_look_runs.csv").groupby(["policy", "delay"])["cost"].mean()
    bound = second["Perfect foresight"]
    lines = [("Trend rule", second["Trend rule"], GREY, "--"),
             ("First study: PPO, 1 report", first["PPO, 1 report"], ORANGE, "-"),
             ("Second study: DQN, 4 reports, averaged", second["DQN, 4 reports, averaged"], BLUE, "-")]
    fig, ax = plt.subplots(figsize=(6.2, 3.1), layout="constrained")
    for name, cost, color, style in lines:
        ax.plot([0, 1, 2], 100 * (cost / bound - 1), color=color, linestyle=style, linewidth=2, marker="o",
                markersize=6, markeredgecolor="white", label=name)
    ax.set_ylim(0)
    ax.set_xticks([0, 1, 2])
    ax.set_xlabel("Extra weeks of report delay")
    ax.set_ylabel("Cost above perfect foresight (%)")
    ax.legend(fontsize=9, loc="lower right")
    save("second_look")


if __name__ == "__main__":
    older_winters()
    second_look()
    example("Five averaged DQN agents", averaged_agent, 4, "example_final")
    behaviour(averaged_agent, 4, "behaviour_final")
