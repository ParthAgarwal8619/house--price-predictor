"""
House Price Predictor — Unit & Integration Tests
Run: python -m pytest tests.py -v
"""

import pytest
import json
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def trained_artifacts():
    """Train model once for the whole test session."""
    from model import train
    meta = train(save_dir=".")
    return meta

@pytest.fixture(scope="session")
def flask_client(trained_artifacts):
    from app import app
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client

SAMPLE = {
    "area": 2000, "bedrooms": 3, "bathrooms": 2,
    "house_age": 10, "garage_spaces": 2,
    "location_score": 4, "has_pool": 1, "floors": 2,
}

# ── Model tests ─────────────────────────────────────────────────────────────

class TestModel:

    def test_train_returns_metrics(self, trained_artifacts):
        meta = trained_artifacts
        assert "metrics" in meta
        assert "r2" in meta["metrics"]
        assert "mae" in meta["metrics"]

    def test_r2_above_threshold(self, trained_artifacts):
        r2 = trained_artifacts["metrics"]["r2"]
        assert r2 > 0.85, f"R² too low: {r2}"

    def test_predict_positive_price(self, trained_artifacts):
        from model import predict
        price = predict(SAMPLE)
        assert price > 0, "Price must be positive"

    def test_predict_reasonable_range(self, trained_artifacts):
        from model import predict
        price = predict(SAMPLE)
        assert 50_000 < price < 2_000_000, f"Price out of range: {price}"

    def test_larger_area_higher_price(self, trained_artifacts):
        from model import predict
        p_small = predict({**SAMPLE, "area": 800})
        p_large = predict({**SAMPLE, "area": 4000})
        assert p_large > p_small, "Larger area should yield higher price"

    def test_pool_adds_value(self, trained_artifacts):
        from model import predict
        p_no   = predict({**SAMPLE, "has_pool": 0})
        p_pool = predict({**SAMPLE, "has_pool": 1})
        assert p_pool > p_no, "Pool should add value"

    def test_older_house_cheaper(self, trained_artifacts):
        from model import predict
        p_new = predict({**SAMPLE, "house_age": 0})
        p_old = predict({**SAMPLE, "house_age": 50})
        assert p_new > p_old, "Newer house should be more expensive"

    def test_better_location_higher_price(self, trained_artifacts):
        from model import predict
        p_rural = predict({**SAMPLE, "location_score": 1})
        p_prime = predict({**SAMPLE, "location_score": 5})
        assert p_prime > p_rural, "Prime location should be more expensive"

    def test_model_files_exist(self, trained_artifacts):
        assert os.path.exists("house_price_model.pkl")
        assert os.path.exists("scaler.pkl")
        assert os.path.exists("model_metadata.json")

    def test_metadata_has_feature_importance(self, trained_artifacts):
        from model import FEATURE_COLS
        importance = trained_artifacts["feature_importance"]
        for f in FEATURE_COLS:
            assert f in importance, f"Missing importance for feature: {f}"

# ── API tests ───────────────────────────────────────────────────────────────

class TestAPI:

    def test_health_endpoint(self, flask_client):
        r = flask_client.get("/")
        assert r.status_code == 200
        data = json.loads(r.data)
        assert data["status"] == "ok"

    def test_predict_success(self, flask_client):
        r = flask_client.post("/predict",
                              data=json.dumps(SAMPLE),
                              content_type="application/json")
        assert r.status_code == 200
        data = json.loads(r.data)
        assert "predicted_price" in data
        assert "price_range" in data
        assert data["predicted_price"] > 0

    def test_predict_price_range_valid(self, flask_client):
        r = flask_client.post("/predict",
                              data=json.dumps(SAMPLE),
                              content_type="application/json")
        data = json.loads(r.data)
        assert data["price_range"]["low"] < data["predicted_price"]
        assert data["price_range"]["high"] > data["predicted_price"]

    def test_predict_missing_field(self, flask_client):
        bad = {k: v for k, v in SAMPLE.items() if k != "area"}
        r = flask_client.post("/predict",
                              data=json.dumps(bad),
                              content_type="application/json")
        assert r.status_code == 400
        assert "error" in json.loads(r.data)

    def test_model_info_endpoint(self, flask_client):
        r = flask_client.get("/model/info")
        assert r.status_code == 200
        data = json.loads(r.data)
        assert "metrics" in data
        assert "feature_importance" in data

    def test_features_endpoint(self, flask_client):
        r = flask_client.get("/features")
        assert r.status_code == 200
        data = json.loads(r.data)
        assert "area" in data
        assert "bedrooms" in data

# ── Dataset tests ───────────────────────────────────────────────────────────

class TestDataset:

    def test_dataset_shape(self):
        from model import generate_dataset
        df = generate_dataset(n_samples=200)
        assert len(df) == 200
        assert "price" in df.columns

    def test_no_negative_prices(self):
        from model import generate_dataset
        df = generate_dataset(n_samples=500)
        assert (df["price"] >= 0).all()

    def test_csv_saved(self, trained_artifacts):
        assert os.path.exists("housing_data.csv")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
