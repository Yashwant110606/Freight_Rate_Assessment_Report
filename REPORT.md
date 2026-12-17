# Freight Rate Prediction — Assessment Report

## 1. Data Exploration & Quality Issues

- **Dataset sizes**: `data/train-test.csv` contains 48,000 labeled loads (`2025-01-01` to `2025-10-31`); `data/validation.csv` contains 12,000 unlabeled loads (`2025-11-01` to `2025-12-31`).
- **Negative weights**: Both datasets contain negative `weight` values (minimum `-47,500`). These were corrected by taking `abs(weight)`.
- **Missing values**:
  - `weight` had 300 missing values in train and 165 in validation — imputed using equipment-specific training medians.
  - `market_index` had 374 missing values in train and 249 in validation — imputed using date-level medians, falling back to the global training median.
- **Temporal & market shift**: `market_index` averages `1.083` in Jan–Oct 2025 vs. `0.927` in Nov–Dec 2025, reinforcing the need for a time-based validation split.

## 2. Validation & Data Split Approach

Because `validation.csv` is strictly a **future** 2-month window (`2025-11-01` to `2025-12-31`) relative to `train-test.csv` (`2025-01-01` to `2025-10-31`), a random split would leak future market and seasonal patterns.

Instead, we used a **time-based split**:
- **Training set**: `2025-01-01` to `2025-08-31` (8 months)
- **Validation set**: `2025-09-01` to `2025-10-31` (2 months, matching the 2-month test horizon)

### Validation Results (Sep–Oct 2025, n = 9,523)

- **MAE**: \$147.02
- **RMSE**: \$642.37
- **MAPE**: 6.86%

After validating with early stopping (`best_iteration = 100`), the final LightGBM model was retrained on all 48,000 rows of `train-test.csv` (`2025-01-01` to `2025-10-31`) to predict `validation.csv` and `data/december_chart_inputs.csv`.

## 3. Feature Engineering & Model Choice

- **Model**: LightGBM Regressor (`objective="regression"`, `metric="mae"`, `learning_rate=0.04`, `num_leaves=63`), chosen for strong tabular performance, native categorical support (`pickup`, `delivery`, `equipment`), and robustness to non-linear route/market interactions.
- **Engineered features**:
  - Calendar & cyclical features: `month`, `day`, `dayofweek`, `dayofyear`, `is_weekend`, and sine/cosine encodings of `dayofyear` and `dayofweek`.
  - Geospatial & load features: Haversine distance, road circuity (`distance / haversine_miles`), `lat_diff`, `lon_diff`, `weight_klbs`, and interaction terms (`distance * market_index`, `distance * quote_signal`).

## 4. December 2025 Prediction Chart

![Candidate December 2025 Predicted Load Rate](scorer_results/candidate_december.png)
