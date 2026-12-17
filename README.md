# Freight Rate Prediction Challenge

Solution for the Spotter Machine Learning Engineer assessment.

## Setup

```bash
python -m pip install -r requirements.txt lightgbm
```

## Run

1. Train the model, validate on the time-based split, and generate predictions:

```bash
python train_and_predict.py
```

2. Validate outputs and generate the December 2025 chart:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Outputs

- `validation_predictions.csv` — 12,000 predicted rates (`load_id,predicted_rate`)
- `data/december_chart_inputs.csv` — 31 daily predictions for December 2025
- `scorer_results/candidate_december.png` — December 2025 predicted rate chart
- `REPORT.md` — Summary of EDA, data-quality fixes, validation split, and model results
