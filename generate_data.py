"""Generates a messy synthetic daily sales history (historical_sales.csv).
Run: python generate_data.py
The data intentionally has missing values, duplicates and outliers so the cleaning step has real work to do.
"""
import numpy as np, pandas as pd

rng = np.random.default_rng(7)
dates = pd.date_range("2023-01-01", "2026-11-30", freq="D")
t = np.arange(len(dates))

trend = 42000 + 28 * t                                           # steady growth
weekly = np.where(dates.dayofweek >= 5, 1.18, 1.0)               # weekend lift
month = dates.month.values
season = 1 + 0.12 * np.sin((month - 3) / 12 * 2 * np.pi) + np.where(month >= 10, 0.18, 0)  # festive season
revenue = trend * weekly * season * rng.normal(1, 0.07, len(dates))

df = pd.DataFrame({"date": dates, "revenue": revenue.round(2)})
df["orders"] = (df["revenue"] / rng.normal(1900, 150, len(df))).round()
df["marketing_spend"] = (df["revenue"] * rng.normal(0.08, 0.01, len(df))).round(2)

# --- make it messy ---
df.loc[rng.choice(len(df), 35, replace=False), "revenue"] = np.nan          # missing revenue
df.loc[rng.choice(len(df), 20, replace=False), "orders"] = np.nan           # missing orders
df.loc[rng.choice(len(df), 6, replace=False), "revenue"] *= rng.choice([4, 5, 0.05], 6)  # outliers / entry errors
df = pd.concat([df, df.sample(15, random_state=3)]).sample(frac=1, random_state=5)       # duplicate rows, shuffled
df["date"] = df["date"].dt.strftime("%d-%m-%Y")
df.to_csv("historical_sales.csv", index=False)
print(f"Wrote {len(df)} rows")
