# Seatwise

**Dynamic airfare revenue management — ML demand forecasting, NLP sentiment pricing, and discrete-event Monte-Carlo simulation, benchmarked against a static EMSR baseline.**

[![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](#)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)](#)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.1-1A9CD8)](#)
[![Flask](https://img.shields.io/badge/Flask-3.1-000000?logo=flask&logoColor=white)](#)
[![Transformers](https://img.shields.io/badge/Transformers-4.52-FFD43B)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Seatwise is a research-grade decision-support system for airline revenue management. It combines a route-level Temporal Fusion Transformer, a two-stage XGBoost booking model, a pickup-style remaining-demand model, an NLP sentiment pipeline over 51 destination cities, and a discrete-event booking simulation to set prices day-by-day across a 180-day horizon — then validates the policy with 300 seeded Monte-Carlo scenarios against a static EMSR fare baseline.

---

## Key results

Over 300 Monte-Carlo scenarios spanning routes (long-haul / short-haul / leisure / business), cabins (economy / business) and seasons (summer / winter):

| Metric | Value |
| --- | --- |
| Mean baseline revenue per scenario (static EMSR) | **$1,217,577** |
| Mean dynamic revenue per scenario (Seatwise) | **$1,485,212** |
| Aggregate revenue lift | **+21.98%** (+$267,635 per scenario) |
| Per-scenario mean lift | **+28.26%** (95% CI ±3.15%) |
| Scenarios above baseline | **291 / 300** (97.0%) |
| Best scenario lift | +180.9% (IST–BEY economy, winter) |
| Worst scenario lift | −5.7% (IST–YYZ business, summer) |

**Model accuracy**

| Model | Task | Score |
| --- | --- | --- |
| TFT (route-level, quantile q10 / q50 / q90) | Route-day demand, 30,700 series | q50 WAPE ≈ 5.9% |
| Pickup XGBoost (49 features) | Remaining-demand forecast | MAE 3.45 · WAPE 9.82% · −70.4% vs naive |
| Two-stage XGBoost (Cragg double-hurdle) | Daily booking propensity | Stage-1 AUC 0.835 · Stage-2 MAE 0.78 |
| DeBERTa + GDELT + keyword classifier | City sentiment composite Cv ∈ [−1, 1] | 9 event categories · 416 keywords · 51 cities |

---

## Architecture

![Class diagram](docs/img/architecture.png)

Four layers:

- **Analytics services** — `ForecastBridge`, `SentimentAnalyzer`, `PassengerSegmentation`, `CompetitorEngine`. Demand forecasting (TFT + XGBoost pickup), sentiment scoring, K-Means passenger segments, competitor pricing.
- **Pricing layer** — `PricingEngine`. Computes `P = P_base × M_supply × M_demand × M_sentiment × M_customer`, manages V / K / M / Y fare-class control.
- **Simulation layer** — `SimulationEngine`, `SimClock`. Discrete-event 180-day booking horizon with Negative-Binomial daily demand, cancellations, no-shows, and 5% overbooking; supports `runMonteCarlo(N)` for repeated seeded runs.
- **Domain entities** — `FlightInventory`, `Booking`, `FareClass`.

A sequence diagram for the per-day pricing-simulation loop and a use-case diagram are in [`docs/img/`](docs/img/).

---

## Methodology

**Base price.** Calibrated by OLS on 102,200 historical fare points: economy `P = 4.01 + 0.081 × distance_km` (R² = 0.979), business `P = 100.12 + 0.332 × distance_km` (R² = 0.963).

**Supply multiplier (M_supply).** Days-to-departure boost (×1.30 / ×1.15 / ×1.05 for DTD ≤ 3 / ≤ 7 / ≤ 14) compounded with a load-factor multiplier driven by the pickup model's `expected_final_lf` (×1.40 / ×1.20 / ×1.02 above 0.95 / 0.85 / 0.70). Falls back to a current-LF heuristic when the pickup prediction is unavailable. Saturates at 2.5 when the cabin is sold out.

**Demand multiplier (M_demand).** Damped product `1 + (season × max(special_event, 1.0) × dow − 1) × 0.4`, with season ±2.5%, day-of-week ±0.3%, and special-event indicators sourced from a route–date event tag table.

**Sentiment multiplier (M_sentiment).** `1 + Cv × 0.15`, where `Cv` is the recency-weighted composite of per-article scores `0.65 × DeBERTa_polarity + 0.25 × event_weight + 0.10 × GDELT_tone`, with exponential time decay `e^(−0.05 × hours_old)` per hour.

**Customer multiplier (M_customer).** Indexed against the assigned K-Means passenger segment (six clusters: Business, Diaspora / VFR, Congress / Medical, Early Leisure, Student, Last-Minute Urgent) — its average willingness-to-pay shifts the offered price within `[0.90, 1.20]`.

**Fare classes.** Static V / K / M / Y multipliers (0.50 / 0.75 / 1.00 / 1.50) open and close based on load factor and DTD.

**Baseline.** A static EMSR (Belobaba, 1989) fare-class control with the same V / K / M / Y multipliers, fixed protection levels, and no event / sentiment input.

**Simulation engine.** Discrete-event over a 180-day booking horizon with daily Negative-Binomial demand draws (r = 5, λ from the daily-booking model), cancellations, no-shows, and 5% overbooking. Aircraft is a Boeing 777-300ER (49 business + 300 economy).

**Validation.** `runMonteCarlo(300)` with `seed_i = 1000 + i` across the route × cabin × period grid; aggregates mean revenue lift, standard deviation, and a 95% confidence interval against the static baseline.

---

## Repository structure

```
seatwise/
├── dashboard/                    # Flask app (port 5005)
│   ├── app.py                    # API + page routes
│   ├── pricing_engine.py         # 4-component dynamic pricing
│   ├── simulation_engine.py      # discrete-event simulator + clock
│   ├── forecast_bridge.py        # TFT / pickup / demand-model wrapper
│   ├── competitor_engine.py      # competitor price simulation (THY / PC / EK)
│   ├── network_optimizer.py      # O&D / network-level protection
│   ├── sentiment/                # GDELT fetcher, DeBERTa scorer, keyword classifier
│   ├── report_generator/         # PDF / NLG output (reportlab)
│   ├── templates/  static/       # dashboard UI
│   └── run_company.py            # launcher
├── scripts/
│   ├── data_prep/                # parquet / DuckDB feature pipelines
│   ├── training/                 # train_tft_model.py, train_pickup_xgb.py
│   ├── kaggle/                   # Kaggle training script for TFT
│   ├── calibrate_from_data.py    # base-price / multiplier calibration
│   ├── run_validation.py         # 300-scenario Monte-Carlo harness
│   └── generate_reports.py       # PDF / Excel reports
├── reports/                      # JSON / Markdown analytical outputs (committed)
├── data/                         # raw / processed / models (NOT committed — see data/README.md)
├── docs/img/                     # architecture, sequence, use-case UML
├── requirements.txt
├── LICENSE                       # MIT
└── README.md
```

---

## Setup

Python 3.12 recommended. CPU-only is fine.

```bash
git clone https://github.com/ahmetgokbulut/seatwise.git
cd seatwise
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Add data and trained models to `data/` (see [`data/README.md`](data/README.md) for the expected layout and pipeline), then:

```bash
python dashboard/run_company.py    # dashboard at http://localhost:5005
```

To reproduce the validation suite:

```bash
python scripts/run_validation.py   # writes reports/validation_results.json
python scripts/generate_reports.py # writes reports/*.pdf
```

---

## Limitations and future work

- **Single-hub network.** Routes are modeled as origin-anchored at IST; pure spoke-to-spoke optimization is left to `NetworkOptimizer` and not yet fully wired into the pricing path.
- **Synthetic bookings.** Historical bookings are simulated from calibrated demand functions, not real PNR data. Base-price / pickup / TFT models are fit on the simulated stream — accuracy on real bookings is unmeasured.
- **Sentiment scope.** The DeBERTa head is the off-the-shelf MoritzLaurer multilingual zero-shot classifier; the 416-term keyword lexicon is hand-curated and English-only.
- **EMSR baseline strength.** The baseline uses static protection levels rather than full bid-price control (Talluri & van Ryzin 2004), so the +28% lift is an upper bound relative to a stronger industrial baseline.

Roadmap items: real PNR ingestion, bid-price control baseline, ancillary-revenue layer, network-wide displacement-cost computation, calibrated price-freeze ("buy now / wait") signal for a B2C extension.

---

## License

MIT — see [`LICENSE`](LICENSE).

## Author

[@ahmetgokbulut](https://github.com/ahmetgokbulut)
