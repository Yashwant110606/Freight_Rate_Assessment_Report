from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd


def haversine_miles(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> pd.Series:
    r = 3958.8  # Earth radius in miles
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def clean_and_engineer(
    df: pd.DataFrame,
    weight_medians: dict[str, float],
    global_weight_median: float,
    market_median: float,
) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])

    # Fix negative weights (sign-flip data quality issue) and impute missing weights
    out["weight"] = out["weight"].abs()
    for eq, med in weight_medians.items():
        mask = out["weight"].isna() & (out["equipment"] == eq)
        out.loc[mask, "weight"] = med
    out["weight"] = out["weight"].fillna(global_weight_median)

    # Impute missing market_index using date-level median then global median
    out["market_index"] = out["market_index"].fillna(
        out.groupby("date")["market_index"].transform("median")
    )
    out["market_index"] = out["market_index"].fillna(market_median)

    # Calendar features
    out["month"] = out["date"].dt.month
    out["day"] = out["date"].dt.day
    out["dayofweek"] = out["date"].dt.dayofweek
    out["dayofyear"] = out["date"].dt.dayofyear
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
    out["doy_sin"] = np.sin(2 * np.pi * out["dayofyear"] / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * out["dayofyear"] / 365.25)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7.0)

    # Geo & load features
    hav = haversine_miles(out["pickup_lat"], out["pickup_lon"], out["delivery_lat"], out["delivery_lon"])
    out["haversine_miles"] = hav
    out["circuity"] = out["distance"] / np.maximum(hav, 1.0)
    out["lat_diff"] = out["delivery_lat"] - out["pickup_lat"]
    out["lon_diff"] = out["delivery_lon"] - out["pickup_lon"]
    out["weight_klbs"] = out["weight"] / 1000.0
    out["dist_x_market"] = out["distance"] * out["market_index"]
    out["dist_x_quote"] = out["distance"] * out["quote_signal"]

    for col in ["pickup", "delivery", "equipment"]:
        out[col] = out[col].astype("category")

    return out


FEATURES = [
    "pickup",
    "delivery",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "equipment",
    "weight",
    "weight_klbs",
    "market_index",
    "quote_signal",
    "month",
    "day",
    "dayofweek",
    "dayofyear",
    "is_weekend",
    "doy_sin",
    "doy_cos",
    "dow_sin",
    "dow_cos",
    "haversine_miles",
    "circuity",
    "lat_diff",
    "lon_diff",
    "dist_x_market",
    "dist_x_quote",
]


def main() -> None:
    train_raw = pd.read_csv("data/train-test.csv")
    val_raw = pd.read_csv("data/validation.csv")

    # Compute imputation stats from train_raw only
    pos_weights = train_raw["weight"].abs()
    weight_medians = (
        train_raw.assign(abs_w=pos_weights)
        .groupby("equipment")["abs_w"]
        .median()
        .to_dict()
    )
    global_weight_median = float(pos_weights.median())
    market_median = float(train_raw["market_index"].median())

    train_df = clean_and_engineer(train_raw, weight_medians, global_weight_median, market_median)
    val_df = clean_and_engineer(val_raw, weight_medians, global_weight_median, market_median)

    # Time-based split: Jan-Aug 2025 (train) vs Sep-Oct 2025 (validation)
    split_date = pd.Timestamp("2025-09-01")
    tr_split = train_df[train_df["date"] < split_date]
    va_split = train_df[train_df["date"] >= split_date]

    params = {
        "objective": "regression",
        "metric": "mae",
        "learning_rate": 0.04,
        "num_leaves": 63,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "seed": 42,
        "verbose": -1,
    }
    dtrain = lgb.Dataset(tr_split[FEATURES], label=tr_split["posted_rate"])
    dval = lgb.Dataset(va_split[FEATURES], label=va_split["posted_rate"], reference=dtrain)
    model = lgb.train(
        params,
        dtrain,
        num_boost_round=1200,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    va_pred = np.clip(model.predict(va_split[FEATURES]), 1.0, None)
    y_true = va_split["posted_rate"].to_numpy()

    mae = float(np.mean(np.abs(y_true - va_pred)))
    rmse = float(np.sqrt(np.mean((y_true - va_pred) ** 2)))
    mape = float(np.mean(np.abs((y_true - va_pred) / y_true)) * 100)
    print(f"Time-Split Validation (Sep-Oct 2025, n={len(va_split):,}, best_iter={model.best_iteration}):")
    print(f"  MAE : ${mae:.2f}")
    print(f"  RMSE: ${rmse:.2f}")
    print(f"  MAPE: {mape:.2f}%")

    # Retrain on full train-test.csv (Jan-Oct 2025)
    dfull = lgb.Dataset(train_df[FEATURES], label=train_df["posted_rate"])
    full_model = lgb.train(params, dfull, num_boost_round=model.best_iteration or 1000)

    # 1. Predict validation.csv -> validation_predictions.csv
    val_preds = np.clip(full_model.predict(val_df[FEATURES]), 1.0, None)
    template = pd.read_csv("data/validation_predictions_template.csv")
    pred_map = dict(zip(val_raw["load_id"], np.round(val_preds, 2)))
    template["predicted_rate"] = template["load_id"].map(pred_map)
    template.to_csv("validation_predictions.csv", index=False)
    print(f"Saved validation_predictions.csv ({len(template):,} rows)")

    # 2. Predict data/december_chart_inputs.csv
    dec_raw = pd.read_csv("data/december_chart_inputs.csv")
    # Lookup Lexington & Fort Wayne coordinates from combined data
    combined = pd.concat([train_raw, val_raw], ignore_index=True)
    p_coords = combined[combined["pickup"] == "Lexington"][["pickup_lat", "pickup_lon"]].iloc[0]
    d_coords = combined[combined["delivery"] == "Fort Wayne"][["delivery_lat", "delivery_lon"]].iloc[0]

    dec_in = dec_raw.copy()
    dec_in["pickup_lat"] = float(p_coords["pickup_lat"])
    dec_in["pickup_lon"] = float(p_coords["pickup_lon"])
    dec_in["delivery_lat"] = float(d_coords["delivery_lat"])
    dec_in["delivery_lon"] = float(d_coords["delivery_lon"])

    # Use December 2025 median market_index & quote_signal from validation.csv
    dec_val = val_raw[pd.to_datetime(val_raw["date"]).dt.month == 12]
    dec_in["market_index"] = float(dec_val["market_index"].median())
    dec_in["quote_signal"] = float(dec_val["quote_signal"].median())

    dec_feat = clean_and_engineer(dec_in, weight_medians, global_weight_median, market_median)
    dec_preds = np.clip(full_model.predict(dec_feat[FEATURES]), 1.0, None)
    dec_raw["predicted_rate"] = np.round(dec_preds, 2)
    dec_raw.to_csv("data/december_chart_inputs.csv", index=False)
    print(f"Updated data/december_chart_inputs.csv ({len(dec_raw)} rows)")


if __name__ == "__main__":
    main()
