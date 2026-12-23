"""Load weekly flu plus COVID-19 admissions as one season trace per state."""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

# Seasons are split in time order, so tuning never sees the future.
SPLITS = {"train": (2022, 2023), "validation": (2024,), "test": (2025,)}


def load_traces(split):
    """Return {(state, start_year): array of 26 weekly admissions per million people}."""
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
    for year in SPLITS[split]:
        season = both[(both["date"] >= f"{year}-11-01") & (both["date"] <= f"{year + 1}-04-30")]
        for state, rows in season.groupby("location_name"):
            weekly = rows.sort_values("date")["per_million"].to_numpy()
            if len(weekly) != 26 or pd.isna(weekly).any():
                raise ValueError(f"incomplete season for {state} {year}")
            traces[(state, year)] = weekly
    return traces
