"""
House Price Predictor — Exploratory Data Analysis & Visualizations
Generates charts saved to ./charts/
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

os.makedirs("charts", exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid")
PALETTE = "viridis"

# ── Load / generate data ────────────────────────────────────────────────────
CSV = "housing_data.csv"
if not os.path.exists(CSV):
    from model import generate_dataset
    df = generate_dataset()
    df.to_csv(CSV, index=False)
    print(f"Generated {len(df):,} rows → {CSV}")
else:
    df = pd.read_csv(CSV)
    print(f"Loaded {len(df):,} rows from {CSV}")

FEATURES = ["area", "bedrooms", "bathrooms", "house_age",
            "garage_spaces", "location_score", "has_pool", "floors"]

# ── 1. Price distribution ───────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(df["price"] / 1_000, bins=50, color="#4f46e5", edgecolor="white", linewidth=0.5)
axes[0].set(title="Price Distribution", xlabel="Price ($K)", ylabel="Count")
sns.boxplot(y=df["price"] / 1_000, ax=axes[1], color="#818cf8")
axes[1].set(title="Price Box Plot", ylabel="Price ($K)")
plt.suptitle("House Price Distribution", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("charts/01_price_distribution.png", dpi=150)
plt.close()
print("✅  chart 1 saved")

# ── 2. Correlation heat-map ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 8))
corr = df[FEATURES + ["price"]].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, ax=ax, vmin=-1, vmax=1)
ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("charts/02_correlation_heatmap.png", dpi=150)
plt.close()
print("✅  chart 2 saved")

# ── 3. Scatter: area vs price ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
scatter = ax.scatter(df["area"], df["price"] / 1_000,
                     c=df["location_score"], cmap=PALETTE, alpha=0.5, s=20)
plt.colorbar(scatter, ax=ax, label="Location Score")
ax.set(title="Area vs Price (coloured by Location)", xlabel="Area (sq ft)", ylabel="Price ($K)")
plt.tight_layout()
plt.savefig("charts/03_area_vs_price.png", dpi=150)
plt.close()
print("✅  chart 3 saved")

# ── 4. Price by bedrooms & bathrooms ───────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
df.groupby("bedrooms")["price"].median().div(1_000).plot(
    kind="bar", ax=axes[0], color="#6366f1", edgecolor="white")
axes[0].set(title="Median Price by Bedrooms", xlabel="Bedrooms", ylabel="Median Price ($K)")
df.groupby("bathrooms")["price"].median().div(1_000).plot(
    kind="bar", ax=axes[1], color="#06b6d4", edgecolor="white")
axes[1].set(title="Median Price by Bathrooms", xlabel="Bathrooms", ylabel="Median Price ($K)")
plt.suptitle("Room Count vs Price", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("charts/04_rooms_vs_price.png", dpi=150)
plt.close()
print("✅  chart 4 saved")

# ── 5. Feature importance (from saved metadata) ────────────────────────────
import json, os
META = "model_metadata.json"
if os.path.exists(META):
    with open(META) as f:
        meta = json.load(f)
    importance = meta["feature_importance"]
    labels, vals = zip(*sorted(importance.items(), key=lambda x: x[1]))
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(labels, vals, color=plt.cm.viridis(np.linspace(0.2, 0.9, len(vals))))
    ax.set(title="Feature Importance (Gradient Boosting)", xlabel="Importance Score")
    plt.tight_layout()
    plt.savefig("charts/05_feature_importance.png", dpi=150)
    plt.close()
    print("✅  chart 5 saved")
else:
    print("⚠️  model_metadata.json not found — run model.py first for chart 5")

# ── 6. Age vs Price ─────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(df["house_age"], df["price"] / 1_000,
           c=df["area"], cmap="plasma", alpha=0.4, s=18)
ax.set(title="House Age vs Price", xlabel="Age (years)", ylabel="Price ($K)")
sm = plt.cm.ScalarMappable(cmap="plasma",
     norm=plt.Normalize(df["area"].min(), df["area"].max()))
plt.colorbar(sm, ax=ax, label="Area (sq ft)")
plt.tight_layout()
plt.savefig("charts/06_age_vs_price.png", dpi=150)
plt.close()
print("✅  chart 6 saved")

print("\n🎉  All charts saved to ./charts/")
