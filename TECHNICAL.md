# TTC Delay Predictor: technical details

The [README](README.md) gives the short version. This file has the details: how to run every step,
the data problems and how they are fixed, the features, the publication lag, the full results,
the API reference, Docker and how to refresh the served snapshot.

## Contents

- [Project aims](#project-aims)
- [Setup](#setup)
- [Pipeline commands](#pipeline-commands)
- [Exploratory findings](#exploratory-findings)
- [Ingest data](#ingest-data)
- [Weather station](#weather-station)
- [Clean data](#clean-data)
- [Build features](#build-features)
- [The publication lag](#the-publication-lag)
- [Train models](#train-models)
- [Full results](#full-results)
- [What drives delays](#what-drives-delays)
- [Prediction API](#prediction-api)
- [Docker](#docker)
- [The web page](#the-web-page)
- [Refreshing the snapshot](#refreshing-the-snapshot)
- [CI](#ci)

## Project aims

Most existing TTC delay projects are dashboards or analyses of the past. This project aims to:

- **Forecast**: predict delay probability for a line and hour, not just describe history.
- **Deploy**: serve predictions through an API and a web page.
- **Maintain**: retrain when the TTC publishes new months (a manual step, see
  [Refreshing the snapshot](#refreshing-the-snapshot)), refuse to serve a model that does not beat
  the baseline, report through `/health` when the snapshot has expired, and run CI on every change.
  There is no automated drift monitoring.

## Setup

```bash
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"   # Windows; use .venv/bin/pip on Linux/macOS
.venv/Scripts/pre-commit install
```

`.[dev]` installs everything (the pipeline, the `train` extra with LightGBM, MLflow and matplotlib,
the `serve` extra with FastAPI and uvicorn, Streamlit for the page, and the test and lint tools).
The Docker image installs only `.[serve]`.

## Pipeline commands

Each step reads the previous step's output; run them from the repo root.

| step | command | reads | writes |
|---|---|---|---|
| ingest | `ttc-ingest` | TTC open data, ECCC weather | `raw/` |
| clean | `ttc-clean` | `raw/` | `data/ttc.duckdb` |
| features | `ttc-features --gap-days 75` | `data/ttc.duckdb` | `data/features_gap75d.parquet` |
| train | `ttc-train --gap-days 75 --recency` | the feature table | `reports/results_gap75d.*`, `models/model_gap75d.joblib` |
| drivers | `ttc-drivers --gap-days 75` | the model bundle | `reports/drivers_gap75d.md`, `reports/figures/drivers_gap75d.png` |
| export-serving | `ttc-export-serving --gap-days 75` | the bundle and the feature table | `serving/model.joblib`, `serving/history.parquet` |
| sample | `ttc-sample --out scratch/data/features.parquet` | nothing | a small synthetic feature table |

`raw/`, `data/`, `models/` and `mlflow.db` are git-ignored; `reports/` and `serving/` are committed.

## Exploratory findings

The full version of the README's three findings.

The EDA notebook, [`notebooks/02_eda.ipynb`](notebooks/02_eda.ipynb), explores the cleaned data with six charts (in `reports/figures/`). The measure is the share of line-hours with a delay of 10+ minutes. Three findings:

1. **The line 1 delay rate rose 2.5× from 2020 to 2024 (4.3% to 10.7%), in two phases.** Over the same window the count of 10+ minute incidents (all lines) rose by 980, of which security explains 53%; the first phase, 2020→2023, is mostly security (70% of that rise), while in 2023→2024 security fell (923 to 816) and the step came from infrastructure (+132) and passenger (+81). The test period's base rate is 1.7× training's (5.4% vs 3.2%) on the full grid; on the model's lines (1, 2 and 4, in service hours) it is 6.2% vs 4.5%, 1.4×, because line 3's low rate dragged the training average down. Either way, calibration matters. The data cannot tell more incidents apart from a change in logging.
2. **Evenings beat mornings and Sunday is quietest.** Line 1 peaks at 9.0% at 17:00 against 6.9% at 08:00 in the 07:00–09:00 morning rush; Sunday is 4.4% on lines 1–2 against 6.1% on Friday, except Sunday 08:00 (10.5%), where 39% of incidents are infrastructure-group (vs 8% in other Sunday hours, 09:00–23:00). The first hour of service runs at 1.2×–2.5× the rest of the morning on each day type (Mon–Fri 05:00 6.3%, Sat 06:00 8.5%, Sun 08:00 10.5%, against 5.2%, 3.5% and 4.2% over their other 07:00–11:00 hours), consistent with a start-of-service pattern (a hypothesis).
3. **Weather alone matters less than hour, line or year, but freezing and wet hours stand out:** 4.2% against 3.2% for dry hours at or above 0 °C (+33% on all lines, interval +18% to +49%; +28% on lines 1–2; optimistic: assumes independent line-hours), and +40% from 2022 on.

## Ingest data

Run `ttc-ingest` from the repo root: the default `--config config.toml` is relative to the
current directory (or pass `--config` with a path).

```bash
.venv/Scripts/ttc-ingest                  # everything
.venv/Scripts/ttc-ingest --only ttc       # or --only weather
.venv/Scripts/ttc-ingest --config other.toml
```

Downloads TTC subway delay files and hourly weather into `raw/` (git-ignored), as downloaded.
Configuration lives in `config.toml`. It prints a summary per source and a `FAILED <label>: <message>`
line for each failure; the exit code is 1 if anything failed.

```
raw/ttc_subway/<file>, manifest.json     # XLSX/CSV as published by TTC (see below)
raw/weather/<station_id>/<YYYY>-<MM>.csv # one hourly CSV per month
```

The TTC files are not uniform: yearly XLSX files (named `ttc-subway-delay-YYYY.xlsx` or
`ttc-subway-delay-data-YYYY.xlsx`), multi-year files covering Jan 2014 to Apr 2017 and
May to Dec 2017, the delay-codes and readme XLSX files, and a single CSV for 2025 onward.

Reruns are incremental: complete files are skipped, the TTC "since 2025" CSV is re-downloaded
when CKAN reports a new `last_modified`, and the most recent weather months are refetched.
A failed download (e.g. ECCC returning an outage page) is reported and retried on the next run.

## Weather station

Weather comes from **TORONTO CITY** (Climate ID 6158355, Station ID 31688), chosen from ECCC's official `Station Inventory EN.csv` (modified 2026-12-07; `https://collaboration.cmc.ec.gc.ca/cmc/climate/Get_More_Data_Plus_de_donnees/Station%20Inventory%20EN.csv`, saved to the git-ignored `raw/weather/station_inventory.csv`): central downtown location (43.67, -79.40) with hourly records from 2002 to 2026, covering all TTC data since 2014. List candidates with `python -m ttcdelay.stations raw/weather/station_inventory.csv`.

## Clean data

```bash
.venv/Scripts/ttc-clean            # raw/ -> data/ttc.duckdb (~25 s)
.venv/Scripts/ttc-clean --export   # also writes data/<table>.csv for each table
```

`ttc-clean` reads only `raw/`, validates the result and builds a temporary database that replaces
`data/ttc.duckdb` only at the end, so a failed or interrupted run leaves the old file intact. If the
replace fails, the file is probably open in a notebook or another program: close it and rerun.
Reruns rebuild everything from `raw/`. Incident ids stay the same across rebuilds and when new
months are added; an incident the TTC later edits (e.g. corrected minutes or spelling) gets a new id.
Close any DuckDB UI or notebook connection to `data/ttc.duckdb` before re-running `ttc-clean`.

The data problems found and how each is fixed are walked through, with evidence, in [`notebooks/01_data_problems.ipynb`](notebooks/01_data_problems.ipynb).

**Viewing the tables**
- No install needed (read-only, does not block `ttc-clean`):
  `.venv/Scripts/python -c "import duckdb; duckdb.connect('data/ttc.duckdb', read_only=True).sql('FROM delays LIMIT 20').show()"`
- DuckDB UI from Python: `con = duckdb.connect('data/ttc.duckdb')`, then `con.sql("CALL start_ui()")`.
- DuckDB UI from the CLI: `duckdb -ui data/ttc.duckdb`. The `duckdb` command-line tool is a separate
  install; the pip package does not include it.
- The UI opens the file read-write and holds it open: close the UI (and any notebook connection)
  before re-running `ttc-clean`, or the final replace fails.
- VS Code Data Wrangler: open the exported CSVs (`--export`).
- Excel: open the exported CSVs. Close them before rerunning `--export`.

**Tables**
- `delays`: one row per incident per line. Key columns: `incident_id`, `ts`, `date`, `hour`, `line`
  (`1`-`4`), `multi_line`, `station` (canonical) / `station_raw`, `code`, `code_group`,
  `code_in_lookup`, `min_delay`, `min_gap`, `bound`, `vehicle`, `source`.
- `delay_codes`: `code`, `description`, `source`, `code_group` (`source = data_only` for codes seen in
  delays but in no lookup).
- `weather_hourly`: `ts_local` (local wall-clock), `date` and `hour` (local wall-clock join keys
  matching `delays.date` / `delays.hour`), `ts_lst`, `temp_c`, `precip_mm`, `rel_hum_pct`,
  `pressure_kpa`, plus `wind_kmh`, `visibility_km`, `weather_text` (empty at this station).
- `data_quality`: `check_name`, `value`, `detail`: counts of every fix and drop.

**Decisions**
1. 0-minute rows are kept (`min_delay = 0`); the >=10-minute target is applied later.
2. Multi-line incidents (e.g. `YU/BD`) are exploded to one row per line, with the same `incident_id`
   and `multi_line = True`. Deduplicate on `incident_id` when summing minutes.
3. Lines are `1` (Yonge-University), `2` (Bloor-Danforth), `3` (Scarborough RT), `4` (Sheppard).
   Unmappable lines are dropped and counted.
4. Codes missing from every lookup get a group from their prefix, with `code_in_lookup = False`;
   unrecognised prefixes go to `unknown`.
5. Weather is converted from LST (UTC-5, no DST) to `America/Toronto` local time. The repeated
   autumn hour keeps the first row; the missing spring hour has no row.
6. Wind, visibility and weather text are kept although empty at this station (known limitation).
7. Line 3 rows after its closure (2023-07-24) are dropped as data-entry errors (`line3_after_closure`).
8. `incident_id` is a hash of the stripped, upper-cased raw Station/Code/Bound/Line text plus minutes,
   gap and vehicle, stable across rebuilds and new months (improving the station/line mapping does not
   change ids; a TTC edit to those fields does). Incidents identical in every field are treated as one duplicate.
9. A row with an impossible timestamp (before 2014 or in the future) or delay/gap (outside 0–1440 minutes)
   is dropped and counted (`ts_out_of_range`, `minutes_out_of_range`) instead of stopping the run.
   Missing weather hours are counted from the configured start month up to the time of the run, so a
   month that failed to download at either end shows up in `weather_missing_hours`.

## Build features

`holidays` became a dependency with this step, so a checkout installed before it must reinstall the
package first: `.venv/Scripts/pip install -e ".[dev]"`.

```bash
.venv/Scripts/ttc-features                 # data/ttc.duckdb -> data/features.parquet
.venv/Scripts/ttc-features --gap-days 75   # history lagged 75 days -> data/features_gap75d.parquet
```

It reads `data/ttc.duckdb` read-only and writes one row per line × in-service hour (365,461 rows,
29 columns, 2014-01-01 to 2026-11-30). `hit` is 1 when the line's worst delay in that hour is 10+
minutes. The output is git-ignored. Feature groups (`FEATURE_COLUMNS` in `src/ttcdelay/features.py`):

- **Calendar:** `hour`, `weekday`, `month`, weekend, holiday (Ontario), day-before and day-after-holiday, rush-hour and first-hour-of-service flags. Hours 00:00–01:59 belong to the previous service day.
- **Weather:** temperature, precipitation, humidity, pressure (gaps up to 3 hours forward-filled), plus `freezing`, `wet` and `freezing_wet` flags.
- **History:** this line's delay rate over the last 7, 30 and 90 days (all hours, and the same hour only) and `days_since_major` (a 30+ minute delay). Only the past is used; `--gap-days` adds a publication lag (see [The publication lag](#the-publication-lag)).

**Closed hours are dropped:** 02:00–04:59 every day and 05:00–06:59 on Sundays hold 135 of the 13,801
hits. On the model's lines (1, 2 and 4) the base rates are therefore train 4.5% (4.48%), validate 7.1%, test 6.2%; 3.7% is the all-lines training figure, including line 3. The EDA notebook
([`notebooks/02_eda.ipynb`](notebooks/02_eda.ipynb)) uses the full grid of all lines, closed hours
included, where the rates are train 3.2%, validate 6.2% and test 5.4%.

## The publication lag

A history feature must see only data from before its row. "Before" can mean the previous hour (a
`shift(1)` on the hourly grid, the usual choice), the previous day, or the previous day minus a
publication lag. The deployed API can only know what the TTC has published, and the TTC publishes
delay data in batches, one to two months late. A model trained on last hour's delays scores well
offline but relies on information the live service never has. That is leakage which passes the
usual "no future data" test, and it makes offline scores optimistic.

So the history windows end at the **service day before** the row's service day (no same-day data,
even from earlier hours; the 00:00–01:59 hours belong to the previous service day, so keying on the
calendar date would let them see their own evening). On top of that, `ttc-features --gap-days g`
pushes the window back: a row on service date `s` sees only service dates up to `s − g − 1`. The
history features are computed from a separate history frame, so the API runs the same code for
future hours as training did for past ones. If a row's window would reach past the last complete
day of data (`data_end`), its history features are missing rather than a rate over fewer days, and
the API refuses that request. A test checks the strict rule: changing any hit on or after
`d − gap_days` leaves every history feature for date `d` unchanged.

The lag is a rule, not a fixed number: `gap_days` must be at least the latest service date the API
must serve, minus `data_end`, minus 1. Equivalently, `servable_until = data_end + gap_days + 1`. The
gap has to cover the worst publication delay plus the forecast horizon, not the average one: the
TTC's lag swings by about a month between batches.

Three lags were trained on the same data (last delay date 2026-11-30, `data_end` 2026-11-29). The
logistic model was selected each time:

| gap_days | 2024 PR-AUC | 2025–26 PR-AUC | 2024 gain over baseline (95% interval) | gate |
|---|---|---|---|---|
| 0 | 0.1341 | 0.1211 | [-0.0001, +0.0189] | fails (exit 3) |
| 75 | 0.1344 | 0.1158 | [+0.0004, +0.0192] | passes |
| 151 | 0.1325 | 0.1168 | [-0.0018, +0.0176] | fails (exit 3) |

The 75-day lag cost 0.0053 PR-AUC on 2025–26 (0.1211 to 0.1158) and nothing on 2024. The 2025–26
intervals overlap (0.1137–0.1302 and 0.1096–0.1239), so the cost is within the noise: most of the
signal comes from long-term line and hour patterns, and very recent history adds little. The 151-day
lag would have let the API serve until 2027-04-30, but it failed the beats-baseline gate. All three
lags score within noise of each other, so picking 75 is a judgment call, not a measured win. Gap 0
also fails the gate by a hair, which shows how close the logistic model sits to the baseline: the
gate outcome flips on differences far inside the noise. The API serves the 75-day model, until
`data_end` + 76 days = 2027-02-13, and is refreshed when new TTC months are published.

## Train models

```bash
.venv/Scripts/ttc-train --recency                 # data/features.parquet (gap 0)
.venv/Scripts/ttc-train --gap-days 75 --recency   # data/features_gap75d.parquet
.venv/Scripts/mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse the runs
```

Run `ttc-features` first (with the matching `--gap-days`). `--gap-days N` selects the feature table; `--recency` adds the recency-weighted LightGBM candidate. It fits a baseline, logistic regression and LightGBM, picks the one with the best 2024 PR-AUC, and writes `reports/results_gap{N}d.md` and `.csv`, `reports/figures/calibration_gap{N}d.png` and the git-ignored bundle `models/model_gap{N}d.joblib`. Runs are logged to MLflow (`mlflow.db`, git-ignored). Exit codes: 0 on success, 1 on a missing feature table or an error, 3 if the selected model does not beat the baseline on 2024 (all outputs, including the bundle, are still written). The gap-0 and gap-151 runs currently exit 3 and the gap-75 run exits 0 (see [Full results](#full-results)).

`ttc-train` needs the `train` extra (included in `.[dev]`). To try the training step without the real data, `ttc-sample` writes a small deterministic synthetic feature table; CI uses it for its training gate. Point everything at a scratch directory so the real `data/`, `reports/` and `models/` are untouched:

```bash
.venv/Scripts/ttc-sample --out scratch/data/features.parquet
.venv/Scripts/ttc-train --data-dir scratch/data --reports-dir scratch/reports \
  --models-dir scratch/models --tracking-uri sqlite:///scratch/mlflow.db
```

## Full results

On 2025–26 data held out from all fitting, the selected model (logistic regression, 75-day publication lag) scores PR-AUC 0.116 against 0.112 for the historical-rate baseline, a gain whose 95% interval ([-0.001, +0.011]) includes zero. On 2024 the gain is 0.009 ([+0.0004, +0.019]), just clear of zero. The evidence for an improvement over the historical-rate baseline is weak: the gain clears zero only barely on 2024 (the year the model was selected on, from four candidates, which biases it upward) and not on 2025–26.

Models are fitted on 2018–2023, chosen on 2024 and scored on 2025–26, for lines 1, 2 and 4 in service hours. The baseline is each line × hour × weekday's historical delay rate. "Alert" columns show precision and recall when the riskiest 10% of 2024 line-hours are flagged (the same score threshold is applied to 2025–26, where it flags a different share of hours: 7.8% for logistic).

| model | split | base rate | PR-AUC (95% interval) | lift | Brier | alerts | precision | recall |
|---|---|---|---|---|---|---|---|---|
| baseline | validate | 7.1% | 0.1250 (0.1159–0.1354) | 1.76 | 0.0647 | 10.3% | 13.2% | 19.2% |
| logistic | validate | 7.1% | 0.1344 (0.1251–0.1445) | 1.89 | 0.0636 | 10.0% | 15.1% | 21.2% |
| lightgbm | validate | 7.1% | 0.1233 (0.1155–0.1306) | 1.73 | 0.0639 | 10.0% | 13.7% | 19.2% |
| lightgbm (recency) | validate | 7.1% | 0.1215 (0.1146–0.1295) | 1.71 | 0.0639 | 10.0% | 13.4% | 18.8% |
| baseline | test | 6.2% | 0.1117 (0.1052–0.1190) | 1.81 | 0.0566 | 10.3% | 11.9% | 20.0% |
| logistic | test | 6.2% | 0.1158 (0.1096–0.1239) | 1.87 | 0.0561 | 7.8% | 13.2% | 16.6% |
| logistic + isotonic | test | 6.2% | 0.1120 | 1.81 | 0.0562 | 7.8%* | 13.2%* | 16.6%* |
| lightgbm | test | 6.2% | 0.1114 (0.1050–0.1189) | 1.80 | 0.0562 | 11.3% | 12.3% | 22.5% |
| lightgbm (recency) | test | 6.2% | 0.1081 (0.1015–0.1155) | 1.75 | 0.0563 | 10.9% | 12.1% | 21.5% |

\* The "+ isotonic" row's alert figures are the raw model's, because alerts use the raw-score threshold. Intervals are block bootstraps over service days (500 resamples). Every column (n, ROC-AUC, log loss, mean prediction, the intervals on differences from the baseline, and the isotonic rows for every model) is in [`reports/results_gap75d.md`](reports/results_gap75d.md); the other lags are in [`reports/results_gap0d.md`](reports/results_gap0d.md) and [`reports/results_gap151d.md`](reports/results_gap151d.md).

Rider summary (the threshold was set on 2024's riskiest 10%, which on 2025–26 is 8%): warning on the riskiest 8% of line-hours in 2025–26, 13% of warnings were followed by a 10+ minute delay (the base rate is 6.2%), and the warnings caught 17% of all line-hours with such a delay.

![Calibration by decile, validate and test](reports/figures/calibration_gap75d.png)

Each line is a model: points are deciles of predicted probability against the share of those hours that had a 10+ minute delay; the dashed diagonal is perfect calibration. The baseline sits above the diagonal on both splits: it predicts 4.5% on average against a 6.2% base rate in 2025–26, so it under-predicts. Logistic regression tracks the diagonal on 2025–26 (mean prediction 6.4% against 6.2%) and slightly under-predicts 2024 (6.5% against 7.1%). Recalibrating on 2024 with isotonic regression did not help: it raised the 2025–26 mean prediction to 6.9%, above the base rate, left the Brier score about the same (0.0562 against 0.0561) and lowered PR-AUC (0.1120 against 0.1158). So the API serves the **raw** probability: on 2025–26 its mean is 6.4% against a 6.2% base rate, and it always agrees with the alert (`alert` is `probability >= threshold`). The 2024-isotonic map stays in the bundle for comparison only; it is a step function that overshoots on 2025–26.

- **Publication lag:** the selected logistic model scores 0.1211 on 2025–26 without the lag (gap 0), 0.1158 with 75 days and 0.1168 with 151 days; the differences are within the bootstrap noise (the marginal intervals overlap, a rough check rather than a paired test). On 2024 the three are 0.1341, 0.1344 and 0.1325. At gap 0 the logistic model's 2025–26 gain over the baseline is outside noise ([+0.0031, +0.0158]); at gap 75 ([-0.0013, +0.0105]) and gap 151 ([-0.0004, +0.0111]) it is not. See [The publication lag](#the-publication-lag).
- **Recency weighting:** it did not help: LightGBM with recency weights scores below plain LightGBM on both splits (0.1215 against 0.1233 on 2024, 0.1081 against 0.1114 on 2025–26).
- **LightGBM against logistic:** the extra flexibility did not pay off on these features: LightGBM scores 0.1233 on 2024 and 0.1114 on 2025–26, level with the baseline (0.1250 and 0.1117), while logistic is higher on both.
- **The beats-baseline gate:** `ttc-train` exits 3 when the selected model's 2024 gain over the baseline has an interval that touches 0. The gap-0 run (lower end -0.0001) and the gap-151 run (-0.0018) fail it; the gap-75 run clears it by 0.0004. `ttc-train` has already written the bundle by then; `ttc-export-serving` is what refuses to promote a bundle that failed (see [Refreshing the snapshot](#refreshing-the-snapshot)).

## What drives delays

`ttc-drivers --gap-days 75` reads the trained bundle in the git-ignored `models/` folder, so it
needs `ttc-train --gap-days 75` first, and turns the logistic model's weights into odds ratios:
[`reports/drivers_gap75d.md`](reports/drivers_gap75d.md) has the full table and
[`reports/figures/drivers_gap75d.png`](reports/figures/drivers_gap75d.png) the chart shown in the
README. In a fresh clone, `ttc-drivers --bundle serving/model.joblib` reproduces both from the
committed serving bundle. How to read it:

- Line, weekday and month effects compare a category with the average of its group. Flags compare
  on with off; continuous inputs (the history rates, the weather values) are per standard deviation.
  Those are different units, so don't rank a flag against a continuous input too finely.
- The weekday-hour rows are the combined effect on an ordinary (non-holiday) Tuesday: the hour's
  weight against the average hour, plus each calendar flag that is on at that hour. The first-service-hour
  flag alone is ×1.72 (on vs off), which is not that hour's risk: the 05:00 hour's own weight offsets
  the flag, so the combined weekday 05:00 effect is far smaller, as the chart's hour panel shows.
- Holiday (×0.78) and weekend (×0.88) are each one flag's weight. A real holiday or weekend also
  turns off the rush-hour flag and, for weekends, changes the weekday weight, so neither figure is
  the whole difference from a normal day.
- The line ratios hold the history rates equal, and those rates differ between lines.
- These are associations in a linear model, not causes. The 7-, 30- and 90-day history rates are
  correlated, so they share weight between them; read them as a group.

## Prediction API

A FastAPI service answers one question: how likely is a 10+ minute delay on this line at this hour? It serves the committed snapshot in `serving/` (the selected gap-75 logistic model, `model.joblib`, and the slim recent delay history it needs, `history.parquet`). Both are written only by `ttc-export-serving` and committed, so CI and the Docker image can see them. Nothing in the API calls an external service or writes files.

```bash
# local (needs the serve extra, which `.[dev]` includes)
.venv/Scripts/uvicorn --factory ttcdelay.api:app_from_env --port 8000
```

FastAPI's interactive docs are at `/docs` on the running API.

Endpoints:

- `GET /health` returns 200 with the model name, `gap_days`, `data_end`, `servable_from` and `servable_until` (the first and last service dates it can answer), the alert threshold, and `expired` / `days_left` (whether today's Toronto date is past `servable_until`, and how many days remain; negative once expired). The image's `HEALTHCHECK` uses it and keeps passing when expired; a client (such as the page) can show "data needs refresh".
- `GET /predict?line=&datetime=&temp_c=&precip_mm=&rel_hum_pct=&pressure_kpa=`. `line` is `1`, `2` or `4`; `datetime` is local Toronto time in ISO 8601 and is floored to the hour.

```bash
curl "http://localhost:8000/predict?line=1&datetime=2027-01-05T17:00"
```

A `+` in a UTC offset must be percent-encoded in URLs (`%2B`), e.g. `datetime=2027-01-05T17:00%2B05:00`.

```json
{"status":"ok","line":"1","datetime":"2027-01-05T17:00:00","service_date":"2027-01-05","probability":0.09616766603482409,"alert":false,"threshold":0.13268215644312564,"alert_rate":0.1,"model":"logistic","weather_provided":[]}
```

- **Probability and alert:** `probability` is the raw model probability (see [Full results](#full-results)). `alert` is `probability >= threshold`, where the threshold (0.1327) flags the riskiest 10% of 2024 line-hours.
- **Weather is optional.** A live request is for a future hour with no recorded weather, so the four weather inputs may be omitted and the model's imputer fills typical values; a caller with a forecast passes it. `weather_provided` lists which inputs were given. Ranges: temperature −50…50 °C, precipitation 0…50 mm (the observed hourly maximum is 47.3 mm), humidity 0…100 %, pressure 90…110 kPa.
- **Closed hours** (02:00–04:59, and Sunday 05:00–06:59) return 200 with `"status": "closed"`, `"probability": null`, `"alert": false`, plus `line`, `datetime` and `service_date`; there is no `threshold`, `model` or `weather_provided`. Hours 00:00–01:59 belong to the previous service day.
- **Errors:** line 3 (closed in 2023), a date outside the servable window, or malformed input returns 422 with a message.
- `GET /predict/day?line=&date=&temp_c=&precip_mm=&rel_hum_pct=&pressure_kpa=` answers all 24 hours of one calendar date (`YYYY-MM-DD`) in one call, which is what the page uses. The reply has `status`, `line`, `date`, `threshold`, `alert_rate`, `model` and `hours`: 24 entries, one per hour 0-23, each with `hour`, `datetime`, `service_date`, `status`, `probability` and `alert`. An hour's `status` is `"ok"` (a probability), `"closed"` (`probability` null) or `"unavailable"` (`probability` null and a `reason`, e.g. an hour before the servable window). Each `"ok"` hour's probability equals `/predict`'s for that hour within float rounding. A bad line, a malformed date or a date wholly outside the window returns 422.

```bash
curl "http://localhost:8000/predict/day?line=1&date=2027-01-05"
```

- **Rate limits:** `/predict` and `/predict/day` count every request, cached or not. `/health` and the docs are not limited. Over a limit the API answers 429 with a `Retry-After` header.
  - **Per client address:** 30 requests a minute (`TTC_RATE_LIMIT_PER_MIN`, 0 disables). The address comes from `X-Forwarded-For`, else the socket peer. `TTC_PROXY_HOPS` (0 when unset) is how many entries the host's proxies append, the caller's address included: the key is that many entries from the right, because anything further left was sent by the caller and can be faked. With 0, or a shorter header, the first entry is used. On Render it is 3, measured live: with it unset, 35 requests with faked first entries all got through, while 31 plain requests hit the limit at the 31st.
  - **Trusted page token:** the public page sends a shared token in `X-TTC-Client-Token`. When it matches the API's `TTC_TRUSTED_CLIENT_TOKEN` (unset: nobody is trusted), the page's requests share one bucket of 120 a minute (`TTC_TRUSTED_RATE_LIMIT_PER_MIN`, 0 disables) instead, because every visitor of the page reaches the API from the same Streamlit server address.
  - **Overall cap:** if the proxy setting is wrong, a caller can fake `X-Forwarded-For` and get a fresh per-address bucket on every request. As a backstop, all requests without the trusted token together are therefore also capped at 60 a minute on the deployed API (`TTC_GLOBAL_RATE_LIMIT_PER_MIN`, configurable: 600 when unset, 0 disables). Over the cap the reply is 429 with "The demo is busy right now. Please try again in a minute." A request already refused by its per-address limit does not use any of the overall budget.
- **Servable window.** The history features lag the request by 75 days (the TTC publishes in batches), and the snapshot's data ends 2026-11-29, so service dates from 2026-04-08 to **2027-02-13** can be answered. The 75-day lag is a deliberate choice: serving until 2027-04-30 would have needed 151 days, and that model failed the beats-baseline gate (see [The publication lag](#the-publication-lag)). After 2027-02-13 the demo stops answering for later hours until the snapshot is refreshed with newly published TTC months.

## Docker

```bash
# installs only `.[serve]`; library versions pinned in docker/constraints.txt
docker build -t ttc-api .
docker run -p 8000:8000 ttc-api
```

The image copies `serving/` last, runs as a non-root user, listens on `$PORT` (default 8000) and has
a `HEALTHCHECK` on `/health`. `render.yaml` deploys the same image on Render's free plan, only once
the branch's CI checks pass, and has Render generate `TTC_TRUSTED_CLIENT_TOKEN`.

## The web page

`web/app.py` is a Streamlit page: pick a line, a date and an hour, and it shows the chance of a 10+
minute delay plus a chart of the whole day from `/predict/day`. It talks only to the API and never
imports `ttcdelay`. Run it locally against a local API:

```bash
.venv/Scripts/streamlit run web/app.py   # uses http://127.0.0.1:8000 unless TTC_API_URL is set
```

On Streamlit Community Cloud it reads `TTC_API_URL` and `TTC_CLIENT_TOKEN` from the app's secrets
and installs `web/requirements.txt`. The API's free host sleeps when idle, so the page calls
`/health` first and waits up to 150 seconds; answers are cached for 10 minutes.

## Refreshing the snapshot

The API stops answering after 2027-02-13 unless the snapshot is refreshed with newer TTC months.
Run from the repo root, with the `train` extra installed:

```bash
.venv/Scripts/ttc-ingest && .venv/Scripts/ttc-clean \
  && .venv/Scripts/ttc-features --gap-days 75 \
  && .venv/Scripts/ttc-train --gap-days 75 --recency \
  && .venv/Scripts/ttc-export-serving --gap-days 75
```

- **Delete partial weather months first.** A month downloaded before it ended has only part of its
  hours, and `ttc-ingest` refetches only the current and previous month. Before ingesting, delete
  `raw/weather/31688/` files from the month before the previous refresh onward (for the first
  refresh, `2026-11.csv` and later).
- `ttc-export-serving` refuses a bundle that did not beat the baseline on 2024 (the same gate as `ttc-train`'s exit 3) and a bundle whose model needs LightGBM (the image installs only the `serve` extra), so a retrain that fails it cannot reach the API. `ttc-train` writes the bundle before it exits 3, which is why promotion happens in this separate step.
- After a refresh, `servable_until` moves later. Some tests in `tests/test_api.py` and the CI smoke
  test name the current window (2026-04-08 to 2027-02-13) and need updating, as do the dates here
  and in the README. Then rerun `ttc-drivers --gap-days 75` and commit `serving/`, `reports/` and
  the updated tests.

## CI

The full tests run in CI on every push (`.github/workflows/ci.yml`): lint, the test suite, a training run on the synthetic table from `ttc-sample` (exercising the gate), and a Docker build with a smoke test of `/health` and `/predict`.

`serving/model.joblib` is a pickle, and loading a pickle runs code, so `.github/workflows/model-guard.yml`
fails any pull request from a fork that changes a file under `serving/` or any `.joblib` or `.pkl`
file. It never checks out the pull request's code. It runs on `pull_request` (GitHub blocks
`pull_request_target` in public repos by default), so a fork could edit it in the same pull
request: it is a tripwire, and reading the diff before merging is the real protection.
