"""Download the public admissions files into data/raw."""
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
BASE = "https://raw.githubusercontent.com"
FILES = {
    "flu_admissions.csv": f"{BASE}/cdcepi/FluSight-forecast-hub/main/target-data/target-hospital-admissions.csv",
    "covid_admissions.csv": f"{BASE}/CDCgov/covid19-forecast-hub/main/target-data/covid-hospital-admissions.csv",
}
FLUSURV = f"{BASE}/reichlab/flusion/main/data-raw/influenza-flusurv/flusurv-rates/old-flusurv-rates.csv"

if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        urlretrieve(url, RAW / name)
        print("saved", RAW / name)

    # Keep only the all-ages rates of single areas from the much larger file.
    rates = pd.read_csv(FLUSURV)
    rates = rates[(rates["age_label"] == "Overall") & (rates["region"] != "Entire Network")]
    rates[["region", "wk_end", "sea_label", "weeklyrate"]].to_csv(RAW / "flusurv_rates.csv", index=False)
