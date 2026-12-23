"""Download the two public admissions files into data/raw."""
from pathlib import Path
from urllib.request import urlretrieve

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
BASE = "https://raw.githubusercontent.com"
FILES = {
    "flu_admissions.csv": f"{BASE}/cdcepi/FluSight-forecast-hub/main/target-data/target-hospital-admissions.csv",
    "covid_admissions.csv": f"{BASE}/CDCgov/covid19-forecast-hub/main/target-data/covid-hospital-admissions.csv",
}

if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        urlretrieve(url, RAW / name)
        print("saved", RAW / name)
