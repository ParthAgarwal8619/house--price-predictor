"""
House Price Prediction Model
Train and save a machine learning model for predicting house prices.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import json
import os

# ──────────────────────────────────────────────
# 1. Generate synthetic training data
# ──────────────────────────────────────────────

def generate_dataset(n_samples: int = 2000, random_state: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic housing dataset."""
    rng = np.random.default_rng(random_state)

    area       = rng.integers(500, 5000, n_samples)          # sq ft
    bedrooms   = rng.integers(1, 7, n_samples)
    bathrooms  = rng.integers(1, 5, n_samples)
    age        = rng.integers(0, 60, n_samples)              # years old
    garage     = rng.integers(0, 4, n_samples)               # garage spaces
    location   = rng.choice([1, 2, 3, 4, 5], n_samples)     # 1=rural … 5=prime urban
    pool       = rng.choice([0, 1], n_samples, p=[0.7, 0.3])
    floors     = rng.integers(1, 4, n_samples)

    # Price formula with realistic correlations + noise
    price = (
        50_000
        + area        * 120
        + bedrooms    * 8_000
        + bathrooms   * 12_000
        - age         * 1_500
        + garage      * 10_000
        + location    * 25_000
        + pool        * 30_000
        + floors      * 5_000
        + rng.normal(0, 15_000, n_samples)
    )
    price = np.clip(price, 50_000, None)  # no negative prices

    return pd.DataFrame({
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "house_age": age,
        "garage_spaces": garage,
        "location_score": location,
        "has_pool": pool,
        "floors": floors,
        "price": price.astype(int),
    })


# ──────────────────────────────────────────────
# 2. Train the model
# ──────────────────────────────────────────────

FEATURE_COLS = ["area", "bedrooms", "bathrooms", "house_age",
                "garage_spaces", "location_score", "has_pool", "floors"]

def train(save_dir: str = ".") -> dict:
    print("⏳  Generating dataset …")
    df = generate_dataset()
    df.to_csv(os.path.join(save_dir, "housing_data.csv"), index=False)
    print(f"✅  Dataset saved ({len(df):,} rows)")

    X = df[FEATURE_COLS]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    print("⏳  Training GradientBoostingRegressor …")
    model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.08,
        max_depth=5,
        random_state=42,
    )
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    metrics = {
        "r2":   round(r2_score(y_test, y_pred), 4),
        "mae":  round(mean_absolute_error(y_test, y_pred), 2),
        "rmse": round(np.sqrt(mean_squared_error(y_test, y_pred)), 2),
    }
    print(f"📊  R²={metrics['r2']}  MAE=${metrics['mae']:,.0f}  RMSE=${metrics['rmse']:,.0f}")

    # Feature importance
    importance = dict(zip(FEATURE_COLS, model.feature_importances_.round(4).tolist()))

    # Save artefacts
    joblib.dump(model,  os.path.join(save_dir, "house_price_model.pkl"))
    joblib.dump(scaler, os.path.join(save_dir, "scaler.pkl"))

    meta = {"metrics": metrics, "feature_importance": importance, "features": FEATURE_COLS}
    with open(os.path.join(save_dir, "model_metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("✅  Model artifacts saved.")
    return meta


# ──────────────────────────────────────────────
# 3. Prediction helper
# ──────────────────────────────────────────────

def predict(features: dict, model_dir: str = ".") -> float:
    """
    Predict house price given a dict of feature values.
    Example:
        predict({"area": 1800, "bedrooms": 3, "bathrooms": 2,
                 "house_age": 10, "garage_spaces": 1,
                 "location_score": 3, "has_pool": 0, "floors": 2})
    """
    model  = joblib.load(os.path.join(model_dir, "house_price_model.pkl"))
    scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    row    = pd.DataFrame([features])[FEATURE_COLS]
    row_s  = scaler.transform(row)
    return float(model.predict(row_s)[0])


if __name__ == "__main__":
    meta = train()
    sample = {"area": 2000, "bedrooms": 3, "bathrooms": 2,
              "house_age": 5, "garage_spaces": 2,
              "location_score": 4, "has_pool": 1, "floors": 2}
    price = predict(sample)
    print(f"\n🏠  Sample prediction: ${price:,.0f}")
