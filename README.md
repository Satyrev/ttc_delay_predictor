# TTC Delay Predictor

[![CI](https://github.com/Satyrev/ttc_delay_predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/Satyrev/ttc_delay_predictor/actions/workflows/ci.yml)

Estimates the chance of a 10+ minute delay on a Toronto subway line (1, 2 or 4) in a given hour,
from TTC delay records, weather and the calendar, and serves it through an API and a web page.

- **Live page:** https://ttc-delay-predictor.streamlit.app/
- **API:** https://ttc-delay-api-w656.onrender.com (`/health`, `/predict`, `/predict/day`; interactive docs at [`/docs`](https://ttc-delay-api-w656.onrender.com/docs))
- Free hosting: after a quiet spell both the page and the API sleep. The first visit may show a "wake up" button and then take up to ~2 minutes.

<img src="reports/figures/demo_page.png" alt="The web page: pick a line, date and hour to see the chance of a 10+ minute delay and the risk through the day" width="420">

**Results:** on 2025–26 data held out from all fitting, the served model (logistic regression)
scores PR-AUC 0.116 against 0.112 for a historical-rate baseline (each line × hour × weekday's past
delay rate). The 95% interval on that gain, [-0.001, +0.011], includes zero, so the model beats the
baseline only modestly, if at all. Its probabilities are calibrated (mean
6.4% predicted against a 6.2% base rate). Warning on the riskiest 8% of line-hours, 13% of warnings
were followed by a 10+ minute delay, and the warnings caught 17% of the line-hours with one.

Built with Python, DuckDB, scikit-learn, LightGBM, MLflow, FastAPI, Docker and Streamlit.

## How it works

`ingest → clean → features → train → API → page`

- **Full line × hour grid with zeros:** every in-service hour of every line is a row, including the hours with no delay.
- **Time split:** fitted on 2018–2023, model chosen on 2024, scored on 2025–26.
- **Publication lag:** the TTC publishes delay data in batches, one to two months late, so the history features skip the last 75 days, as the live API must.
- **Beats-baseline gate:** a model whose 2024 gain over the baseline has an interval touching zero is never promoted to the API.
- **Calibration check:** isotonic recalibration was tried and made 2025–26 worse, so it was dropped.
- **Raw probability served:** the API returns the model's own probability, and `alert` is simply `probability >= 0.1327`.

## Exploratory findings

![Delay rate by year and line](reports/figures/03_rate_by_year_and_line.png)

[`notebooks/02_eda.ipynb`](notebooks/02_eda.ipynb) has six charts. The measure is the share of line-hours with a delay of 10+ minutes.

1. **Line 1's delay rate rose 2.5× from 2020 to 2024 (4.3% to 10.7%).** Security incidents explain 53% of the rise in 10+ minute incidents (all lines) over that window; the 2023→2024 step came from infrastructure and passenger incidents. The test years' base rate is 1.4× training's on the model's lines (6.2% vs 4.5%), so calibration matters. The data cannot tell more incidents apart from a change in logging.
2. **Evenings beat mornings and Sunday is quietest.** Line 1 peaks at 9.0% at 17:00 against 6.9% at 08:00; Sunday is 4.4% on lines 1–2 against 6.1% on Friday. The first hour of service runs at 1.2×–2.5× the rest of the morning on each day type.
3. **Weather matters less than hour, line or year, but freezing and wet hours stand out:** 4.2% against 3.2% for dry hours at or above 0 °C (+33%, interval +18% to +49%; optimistic, as it assumes independent line-hours).

## Results

Lines 1, 2 and 4, service hours only. "Alerts" flag the riskiest 10% of 2024 line-hours; the same threshold flags 7.8% of 2025–26.

| model | split | base rate | PR-AUC (95% interval) | Brier | alerts | precision | recall |
|---|---|---|---|---|---|---|---|
| baseline | 2024 | 7.1% | 0.1250 (0.1159–0.1354) | 0.0647 | 10.3% | 13.2% | 19.2% |
| logistic | 2024 | 7.1% | 0.1344 (0.1251–0.1445) | 0.0636 | 10.0% | 15.1% | 21.2% |
| baseline | 2025–26 | 6.2% | 0.1117 (0.1052–0.1190) | 0.0566 | 10.3% | 11.9% | 20.0% |
| logistic | 2025–26 | 6.2% | 0.1158 (0.1096–0.1239) | 0.0561 | 7.8% | 13.2% | 16.6% |
| lightgbm | 2025–26 | 6.2% | 0.1114 (0.1050–0.1189) | 0.0562 | 11.3% | 12.3% | 22.5% |

- The 2024 gain is 0.009 ([+0.0004, +0.019]), just clear of zero, and 2024 is the year the model was picked on from four candidates, which biases it upward.
- LightGBM scored level with the baseline and a recency-weighted LightGBM below it; the extra flexibility did not pay off on these features.
- Publication lags of 0, 75 and 151 days score within noise of each other (2025–26 PR-AUC 0.1211, 0.1158, 0.1168). Only 75 passed the gate, so choosing it is a judgment call, not a measured win.

![Calibration by decile, validate and test](reports/figures/calibration_gap75d.png)

Points are deciles of predicted probability against the observed delay share; the dashed diagonal is perfect calibration. The baseline under-predicts (4.5% on average against 6.2% in 2025–26). Logistic regression tracks the diagonal on 2025–26. Full tables: [`reports/results_gap75d.md`](reports/results_gap75d.md) and [TECHNICAL.md](TECHNICAL.md#full-results).

## What drives delays

![What drives delays: odds ratios from the logistic model](reports/figures/drivers_gap75d.png)

The line matters most: compared with the average line, the odds of a 10+ minute delay are ×1.92 on Line 1, ×1.78 on Line 2 and ×0.29 on Line 4, with the history rates held equal (they differ between lines). On an ordinary non-holiday weekday the late afternoon is riskiest (17:00 ×1.41, 16:00 ×1.30) and parts of the morning are lowest (07:00 ×0.70, 09:00 ×0.72, 11:00 ×0.79), against an average hour with no flag on. The line's recent delay history raises the odds (the 90-day rate carries most of the weight, ×1.39 per standard deviation), and below-freezing hours slightly (×1.15). The holiday (×0.78) and weekend (×0.88) figures are single flag weights, not the whole difference from a normal day. Full table: [`reports/drivers_gap75d.md`](reports/drivers_gap75d.md).

These are associations in a linear model, not causes. The 7-, 30- and 90-day history rates are correlated, so they share weight between them; read them as a group.

## Limitations

- **The gain over the baseline is weak.** The baseline, a table of past delay rates by line, hour and weekday, already captures most of what the model finds.
- **Weather is observed, not forecast.** The model was trained on recorded weather; a live request has none, so the API fills typical values unless the caller passes a forecast. Forecast error is not modelled.
- **History is 75 days old.** The TTC publishes late, so the model never sees the last 75 days of delays.
- **The demo serves until 2027-02-13.** Delay records run to 2026-11-30; the API answers service dates from 2026-04-08 to 2027-02-13 and refuses later ones until the snapshot is refreshed.
- **Data refreshes are manual:** ingest, retrain and re-export when the TTC publishes new months ([TECHNICAL.md](TECHNICAL.md#refreshing-the-snapshot)).
- **Free hosting:** both services sleep when idle, and the API is rate-limited (30 requests a minute per address, and 60 a minute for all direct callers together, both configurable).

## Try it

```bash
API=http://localhost:8000   # or the live API address above
curl "$API/health"
curl "$API/predict?line=1&datetime=2027-01-05T17:00"   # one hour, local Toronto time
curl "$API/predict/day?line=1&date=2027-01-05"         # all 24 hours of a day
```

The `/predict` reply:

```json
{"status":"ok","line":"1","datetime":"2027-01-05T17:00:00","service_date":"2027-01-05","probability":0.09616766603482409,"alert":false,"threshold":0.13268215644312564,"alert_rate":0.1,"model":"logistic","weather_provided":[]}
```

Weather inputs (`temp_c`, `precip_mm`, `rel_hum_pct`, `pressure_kpa`) are optional. Closed hours return `"status": "closed"`; line 3 and dates outside the window return 422.

To run it locally (the API serves the committed snapshot in `serving/`, so no data download is needed):

```bash
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"     # Windows; use .venv/bin/pip on Linux/macOS
.venv/Scripts/uvicorn --factory ttcdelay.api:app_from_env --port 8000
.venv/Scripts/streamlit run web/app.py    # the page, in a second terminal (uvicorn blocks)
.venv/Scripts/python -m pytest -q
```

Or with Docker: `docker build -t ttc-api . && docker run -p 8000:8000 ttc-api`.

## More detail

[TECHNICAL.md](TECHNICAL.md) covers the pipeline commands, the data problems and cleaning
decisions, the weather station and feature groups, why the history features lag 75 days, the full
results, the API reference with rate limits, Docker, and how to refresh the snapshot.
