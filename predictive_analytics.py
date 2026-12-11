"""Predictive Analytics using Historical Data: monthly revenue forecasting.
Run: python predictive_analytics.py
Steps: clean data -> monthly series -> train/test split -> 4 models -> evaluate -> forecast next 6 months
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.holtwinters import ExponentialSmoothing

sns.set_theme(style="whitegrid")
NAVY, TEAL, AMBER, CORAL = "#2f4b7c", "#0f8b8d", "#e9a23b", "#d1495b"
inr = lambda v, _=None: f"₹{v/1e6:.1f}M"

# ---------------------------------------------------------------- 1. LOAD AND CLEAN
raw = pd.read_csv("historical_sales.csv")
print(f"Raw data: {raw.shape[0]} rows | duplicates: {raw.duplicated().sum()} | missing revenue: {raw.revenue.isna().sum()} | missing orders: {raw.orders.isna().sum()}")

df = raw.drop_duplicates().copy()
df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y")
df = df.sort_values("date").set_index("date")

# outliers: compare each day with the rolling median of its neighbours (robust to the outlier itself)
before = df["revenue"].copy()
med = df["revenue"].rolling(15, center=True, min_periods=5).median()
ratio = df["revenue"] / med
outlier = (ratio > 2) | (ratio < 0.5)
print(f"Outliers detected and treated: {int(outlier.sum())}")
df.loc[outlier, "revenue"] = np.nan

# missing values: fill gaps by time-based interpolation
df[["revenue", "orders", "marketing_spend"]] = df[["revenue", "orders", "marketing_spend"]].interpolate("time")
print(f"After cleaning: {df.shape[0]} rows | missing values: {int(df.isna().sum().sum())}\n")

fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
ax[0].plot(before.sort_index(), color=CORAL, lw=.8); ax[0].set_title("Before cleaning (outliers and gaps)")
ax[1].plot(df["revenue"], color=TEAL, lw=.8); ax[1].set_title("After cleaning")
for a in ax: a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"₹{v/1e3:.0f}k"))
plt.tight_layout(); plt.savefig("01_data_cleaning.png", dpi=130); plt.close()

# ---------------------------------------------------------------- 2. MONTHLY SERIES + TREND ANALYSIS
m = df["revenue"].resample("MS").sum().to_frame("revenue")
m["month"] = m.index.month; m["t"] = np.arange(len(m))
print(f"Monthly series: {m.index[0]:%b %Y} to {m.index[-1]:%b %Y} ({len(m)} months)")

dec = m["revenue"].rolling(12, center=True).mean()
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].plot(m["revenue"], color=NAVY, marker="o", ms=3, label="Monthly revenue"); ax[0].plot(dec, color=AMBER, lw=2.5, label="12-month trend")
ax[0].set_title("Monthly revenue and trend"); ax[0].yaxis.set_major_formatter(plt.FuncFormatter(inr)); ax[0].legend()
seas = m.assign(year=m.index.year).pivot(index="month", columns="year", values="revenue")
seas.plot(ax=ax[1], marker="o", ms=3); ax[1].set_title("Seasonality: revenue by month of year"); ax[1].yaxis.set_major_formatter(plt.FuncFormatter(inr))
ax[1].set_xticks(range(1, 13)); plt.tight_layout(); plt.savefig("02_trend_seasonality.png", dpi=130); plt.close()

# ---------------------------------------------------------------- 3. FEATURES AND TIME-BASED SPLIT
def features(frame):
    X = pd.DataFrame({"t": frame["t"]}, index=frame.index)
    for k in range(1, 13): X[f"m{k}"] = (frame["month"] == k).astype(int)
    return X.drop(columns="m1")                         # trend + month-of-year dummies

HOLD = 12                                               # last 12 months are the test set
train, test = m.iloc[:-HOLD], m.iloc[-HOLD:]
print(f"Train: {train.index[0]:%b %Y} to {train.index[-1]:%b %Y} ({len(train)} months) | Test: {test.index[0]:%b %Y} to {test.index[-1]:%b %Y} ({len(test)} months)\n")

def rf_recursive(history, future_frame, seed=42):
    """Random Forest on lag features (lag-1, lag-2, lag-12, month), predicting step by step."""
    def lagfeat(series, month, t):
        return [series[-1], series[-2], series[-12], month, t]
    s = list(history["revenue"].values)
    Xtr = [lagfeat(s[:i], history["month"].iloc[i], history["t"].iloc[i]) for i in range(12, len(s))]
    ytr = s[12:]
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=seed).fit(Xtr, ytr)
    out = []
    for _, r in future_frame.iterrows():
        p = rf.predict([lagfeat(s, r["month"], r["t"])])[0]; out.append(p); s.append(p)
    return np.array(out)

def fit_predict(name, hist, fut):
    if name == "Seasonal Naive (baseline)": return hist["revenue"].values[-12:][: len(fut)] if len(fut) <= 12 else np.resize(hist["revenue"].values[-12:], len(fut))
    if name == "Linear Regression": return LinearRegression().fit(features(hist), hist["revenue"]).predict(features(fut))
    if name == "Random Forest (lags)": return rf_recursive(hist, fut)
    if name == "Holt-Winters": return ExponentialSmoothing(hist["revenue"], trend="add", seasonal="add", seasonal_periods=12).fit().forecast(len(fut)).values

MODELS = ["Seasonal Naive (baseline)", "Linear Regression", "Random Forest (lags)", "Holt-Winters"]

# ---------------------------------------------------------------- 4. EVALUATE
rows, preds = [], {}
for name in MODELS:
    p = fit_predict(name, train, test); preds[name] = p
    y = test["revenue"].values
    rows.append({"Model": name, "MAE": mean_absolute_error(y, p), "RMSE": np.sqrt(mean_squared_error(y, p)),
                 "MAPE_%": np.mean(np.abs((y - p) / y)) * 100, "R2": r2_score(y, p)})
res = pd.DataFrame(rows).set_index("Model").round(2).sort_values("MAPE_%")
print("Model comparison on the 12-month test set (lower error is better):"); print(res.to_string(), "\n")
res.to_csv("model_comparison.csv")
best = res.index[0]; print(f"Best model: {best}\n")

fig, ax = plt.subplots(figsize=(11, 4.8))
ax.plot(train["revenue"], color="#9aa5b8", label="Training data"); ax.plot(test["revenue"], color=NAVY, lw=3, label="Actual (test)")
for (n, p), c in zip(preds.items(), [AMBER, CORAL, TEAL, "#8e6c8a"]): ax.plot(test.index, p, "--", color=c, lw=1.8, label=f"{n}  (MAPE {res.loc[n, 'MAPE_%']:.1f}%)")
ax.set_title("Model predictions vs actual on the test period"); ax.yaxis.set_major_formatter(plt.FuncFormatter(inr)); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig("03_model_comparison.png", dpi=130); plt.close()

resid = test["revenue"].values - preds[best]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(test["revenue"], preds[best], color=TEAL); lim = [min(test["revenue"].min(), preds[best].min()) * .95, max(test["revenue"].max(), preds[best].max()) * 1.05]
ax[0].plot(lim, lim, "--", color="gray"); ax[0].set(title=f"{best}: predicted vs actual", xlabel="Actual", ylabel="Predicted")
ax[1].bar(test.index.strftime("%b %y"), resid, color=[CORAL if r < 0 else TEAL for r in resid]); ax[1].set_title("Prediction error per month (actual - predicted)"); ax[1].tick_params(axis="x", rotation=60)
for a in ax:
    a.yaxis.set_major_formatter(plt.FuncFormatter(inr))
ax[0].xaxis.set_major_formatter(plt.FuncFormatter(inr)); plt.tight_layout(); plt.savefig("04_best_model_accuracy.png", dpi=130); plt.close()

# ---------------------------------------------------------------- 5. FORECAST THE FUTURE
H = 6
future_idx = pd.date_range(m.index[-1] + pd.offsets.MonthBegin(1), periods=H, freq="MS")
fut = pd.DataFrame({"month": future_idx.month, "t": np.arange(len(m), len(m) + H)}, index=future_idx)
fc = fit_predict(best, m, fut)
resid_sd = np.std(test["revenue"].values - preds[best], ddof=1)
out = pd.DataFrame({"forecast_revenue": fc.round(0), "lower_95": (fc - 1.96 * resid_sd).round(0), "upper_95": (fc + 1.96 * resid_sd).round(0)}, index=future_idx.strftime("%b %Y"))
out.index.name = "month"; out.to_csv("forecast_next_6_months.csv")
print(f"Forecast for the next {H} months ({best}):"); print(out.to_string(), "\n")

fig, ax = plt.subplots(figsize=(11, 4.8))
ax.plot(m["revenue"], color=NAVY, marker="o", ms=3, label="Historical revenue")
ax.plot(future_idx, fc, color=CORAL, marker="o", ms=4, lw=2.5, label=f"Forecast ({best})")
ax.fill_between(future_idx, fc - 1.96 * resid_sd, fc + 1.96 * resid_sd, color=CORAL, alpha=.18, label="Approx. 95% range")
ax.set_title(f"Revenue forecast for the next {H} months"); ax.yaxis.set_major_formatter(plt.FuncFormatter(inr)); ax.legend()
plt.tight_layout(); plt.savefig("05_forecast.png", dpi=130); plt.close()

df.to_csv("cleaned_daily_sales.csv"); m[["revenue"]].to_csv("monthly_revenue.csv")
print("Saved: charts (.png), model_comparison.csv, forecast_next_6_months.csv, cleaned_daily_sales.csv, monthly_revenue.csv")
