"""
House Price Predictor - Flask REST API
Run:  python app.py
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import json
import os
import numpy as np
import pandas as pd
from model import predict, train, FEATURE_COLS

app = Flask(__name__)
CORS(app)

MODEL_PATH  = "house_price_model.pkl"
SCALER_PATH = "scaler.pkl"
META_PATH   = "model_metadata.json"

# ──────────────────────────────────────────────
# Auto-train if model files are missing
# ──────────────────────────────────────────────
if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)):
    print("🔧  No saved model found — training now …")
    train()


def load_meta() -> dict:
    with open(META_PATH) as f:
        return json.load(f)


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "House Price Predictor API"})


@app.route("/predict", methods=["POST"])
def predict_price():
    """
    POST /predict
    Body (JSON):
    {
      "area": 1800,
      "bedrooms": 3,
      "bathrooms": 2,
      "house_age": 10,
      "garage_spaces": 1,
      "location_score": 3,
      "has_pool": 0,
      "floors": 2
    }
    """
    data = request.get_json(force=True)
    missing = [f for f in FEATURE_COLS if f not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        features = {k: float(data[k]) for k in FEATURE_COLS}
        price    = predict(features)

        # Confidence range ±8 %
        low  = round(price * 0.92)
        high = round(price * 1.08)

        return jsonify({
            "predicted_price": round(price),
            "price_range":     {"low": low, "high": high},
            "currency":        "USD",
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/model/info", methods=["GET"])
def model_info():
    """Return model metrics and feature importance."""
    meta = load_meta()
    return jsonify(meta)


@app.route("/model/retrain", methods=["POST"])
def retrain():
    """Re-train the model and return updated metrics."""
    meta = train()
    return jsonify({"message": "Model retrained successfully", "metrics": meta["metrics"]})


@app.route("/features", methods=["GET"])
def features():
    """Describe each input feature."""
    desc = {
        "area":           {"type": "int",   "unit": "sq ft",  "range": [500, 5000],  "description": "Total living area"},
        "bedrooms":       {"type": "int",   "unit": "count",  "range": [1, 6],       "description": "Number of bedrooms"},
        "bathrooms":      {"type": "int",   "unit": "count",  "range": [1, 5],       "description": "Number of bathrooms"},
        "house_age":      {"type": "int",   "unit": "years",  "range": [0, 60],      "description": "Age of the house"},
        "garage_spaces":  {"type": "int",   "unit": "count",  "range": [0, 3],       "description": "Number of garage spaces"},
        "location_score": {"type": "int",   "unit": "1-5",    "range": [1, 5],       "description": "Location desirability (1=rural, 5=prime urban)"},
        "has_pool":       {"type": "int",   "unit": "bool",   "range": [0, 1],       "description": "Whether the house has a pool"},
        "floors":         {"type": "int",   "unit": "count",  "range": [1, 3],       "description": "Number of floors"},
    }
    return jsonify(desc)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
