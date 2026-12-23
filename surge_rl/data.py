"""Load weekly flu plus COVID-19 admissions as one season trace per state."""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

# Seasons are split in time order, so tuning never sees the future.
SPLITS = {"train": (2022, 2023), "validation": (2024,), "test": (2025,)}


def load_traces(split):
    """Return {(state, start_year): array of 26 weekly admissions per million people}."""
    return load_winters(SPLITS[split])


def load_winters(years):
    """The same as load_traces, for any of the main winters 2022 to 2025."""
    flu = pd.read_csv(RAW / "flu_admissions.csv", dtype={"location": str}, parse_dates=["date"])
    covid = pd.read_csv(RAW / "covid_admissions.csv", dtype={"location": str}, parse_dates=["target_end_date"])
    covid = covid.rename(columns={"target_end_date": "date"})[["date", "location", "value"]]

    # The flu file gives counts and rates per 100,000, which together give the population.
    seen = flu[flu["value"] > 0]
    population = (seen["value"] / seen["weekly_rate"] * 1e5).groupby(seen["location"]).median()

    both = flu.merge(covid, on=["date", "location"], suffixes=("_flu", "_covid"))
    both = both[both["location"] != "US"]
    both["per_million"] = (both["value_flu"] + both["value_covid"]) / both["location"].map(population) * 1e6

    traces = {}
    for year in years:
        season = both[(both["date"] >= f"{year}-11-01") & (both["date"] <= f"{year + 1}-04-30")]
        for state, rows in season.groupby("location_name"):
            weekly = rows.sort_values("date")["per_million"].to_numpy()
            if len(weekly) != 26 or pd.isna(weekly).any():
                raise ValueError(f"incomplete season for {state} {year}")
            traces[(state, year)] = weekly
    return traces


def load_older(sources=("flu", "covid"), reference=None):
    """Earlier winters, for extra training only.

    "flu" holds ten winters from 14 FluSurv-NET areas, 2010-11 to 2019-20 without the pandemic start.
    "covid" holds the winters 2020-21 and 2021-22, before flu admissions were fully reported.
    Neither counts the same patients as the main data, so each source is multiplied by one factor
    that gives it the median peak of `reference`, by default the main training seasons. Differences within a source remain.
    """
    traces = {}
    if "flu" in sources:
        flu = pd.read_csv(RAW / "flusurv_rates.csv", parse_dates=["wk_end"])
        flu = flu[flu["wk_end"].dt.month.isin([11, 12, 1, 2, 3, 4]) & (flu["sea_label"] != "2009-10")]
        for (area, season), rows in flu.groupby(["region", "sea_label"]):
            traces[("flu", area, int(season[:4]))] = rows.sort_values("wk_end")["weeklyrate"].to_numpy() * 10
    if "covid" in sources:
        main = pd.read_csv(RAW / "flu_admissions.csv", dtype={"location": str})
        main = main[main["value"] > 0]
        population = (main["value"] / main["weekly_rate"] * 1e5).groupby(main["location"]).median()
        covid = pd.read_csv(RAW / "covid_admissions.csv", dtype={"location": str}, parse_dates=["target_end_date"])
        covid = covid[covid["location"] != "US"]
        for year, first in ((2020, "2020-11-07"), (2021, "2021-11-06")):
            last = pd.Timestamp(first) + pd.Timedelta(weeks=25)
            winter = covid[covid["target_end_date"].between(first, last)]
            for place, rows in winter.groupby("location"):
                weekly = rows.sort_values("target_end_date")["value"].to_numpy() / population[place] * 1e6
                traces[("covid", place, year)] = weekly

    target = np.median([t.max() for t in (reference or load_traces("train")).values()])
    older = {}
    for source in sources:
        group = {k: t for k, t in traces.items() if k[0] == source}
        factor = target / np.median([t.max() for t in group.values()])
        older.update({(f"{k[0]} {k[1]}", k[2]): t * factor for k, t in group.items()})
    if any(len(t) != 26 or np.isnan(t).any() for t in older.values()):
        raise ValueError("incomplete older season")
    return older
