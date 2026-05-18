# Data

Large data and model artefacts are not committed to the repository (see
`.gitignore`). This directory documents the expected layout so that the
training and validation scripts under `scripts/` can be re-run on a fresh
clone.

```
data/
├── raw/         # source CSV / Parquet snapshots (flight schedules,
│                # historical bookings, fare-class structures, route
│                # metadata, GDELT exports, news caches)
├── processed/   # cleaned & feature-engineered Parquet tables used by the
│                # training scripts (route-level demand, pickup master,
│                # passenger-cluster master, etc.)
└── models/      # trained model artefacts (TFT checkpoints, XGBoost
                 # pickle/joblib, DeBERTa sentiment head, scaler.pkl)
```

## Reproducing the data pipeline

Run, in order:

```
python scripts/data_prep/flight_snapshot.py
python scripts/data_prep/build_tft_route_daily.py
python scripts/data_prep/build_pickup_master.py
python scripts/data_prep/build_demand_training.py
python scripts/data_prep/build_passenger_clusters.py
python scripts/data_prep/build_demand_functions.py
python scripts/data_prep/add_event_tags.py
python scripts/training/train_tft_model.py
python scripts/training/train_pickup_xgb.py
python scripts/calibrate_from_data.py
```

Validation:

```
python scripts/run_validation.py
python scripts/generate_reports.py
```
