# Data

Snapshot downloaded 2026-12-23. Refresh with `python scripts/fetch_data.py`.

| File | What it is | Source | Licence of the repository |
| --- | --- | --- | --- |
| raw/flu_admissions.csv | Weekly new hospital admissions with confirmed influenza, by US jurisdiction, from 2022-02-05 | https://github.com/cdcepi/FluSight-forecast-hub (target-data) | MIT |
| raw/covid_admissions.csv | Weekly new hospital admissions with confirmed COVID-19, by US jurisdiction, from 2020-08-08 | https://github.com/CDCgov/covid19-forecast-hub (target-data) | Apache 2.0 |
| raw/flusurv_rates.csv | Weekly flu hospitalisation rates per 100,000 in 14 FluSurv-NET areas, 2009-10 to 2019-20. Used only as extra training data | https://github.com/reichlab/flusion (data-raw/influenza-flusurv), a copy of CDC FluSurv-NET made in March 2022 | MIT |

The first two are built from the CDC National Healthcare Safety Network hospital respiratory data.
Hospitals had to report from 2024-11-01; counts between May and October 2024 look incomplete.
Every season used here runs from November to April, so it does not touch that gap.
The files hold counts as they stand today, after later revisions. A live planner would have seen
slightly different first releases. State this as a limitation in the report.
