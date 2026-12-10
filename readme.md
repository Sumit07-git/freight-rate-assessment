# Freight Rate Prediction

Predicts `posted_rate` for 12,000 loads (Nov-Dec 2025) from 48,000 labeled loads (Jan-Oct 2025), plus 31 fixed December predictions for the chart.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  
pip install -r requirements.txt
```

Python 3.10+.

## Data

Place these four files in `data/` (file names exactly as shown):

- `train-test.csv`
- `validation.csv`
- `validation-predictions-template.csv`
- `december-chart-inputs.csv`

## Run

```bash
python code/train.py
```

Takes about 3 minutes on a laptop CPU. It trains the model, writes the outputs, and runs the provided `score.py`, which validates both files and makes the chart.

## Outputs (in `outputs/`)

| File | Purpose |
|---|---|
| `validation_predictions.csv` | Submission file: `load_id,predicted_rate`, 12,000 rows |
| `december_predictions.csv` | Completed December inputs (input to `score.py`) |
| `scorer_results/candidate_december.png` | December chart from `score.py` |

## Approach

- **Split:** chronological, because the validation file is the future. Train Jan-Sep, hold out October; early stopping picks the tree count, then the final model is retrained on all labeled rows.
- **Cleaning:** negative weights converted with `abs()` and flagged; missing weight and market_index filled with training medians plus missing flags; spiked targets (about 1.4%) kept and handled by the loss.
- **Features:** distance, weight, haversine geometry, lat/lon, equipment, pickup/delivery/route categoricals, calendar fields, market_index, quote_signal, and the daily mean quote_signal (`qs_date`, from feature columns only).
- **Model:** CatBoost, depth 8, learning rate 0.04, MAE loss on log(rate), up to 1,500 iterations with early stopping.
- **October holdout result:** MAE 103.72, RMSE 648.93, R^2 0.8198.
- **December chart:** inputs lack `market_index` (training median used) and `quote_signal` (that date's mean from `validation.csv`).

See `report/` for the full write-up.

## Layout

- `code/features.py` cleaning and feature engineering
- `code/train.py` training, prediction, scoring
- `score.py` provided validator and chart script