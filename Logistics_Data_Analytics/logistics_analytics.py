"""
Logistics Data Analytics (basic project)
Requires: pip install pandas numpy matplotlib
Run:      python logistics_analytics.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_FILE = "shipments.csv"


def create_sample_data(path, n=500):
    """Create made-up shipment records for practice."""
    rng = np.random.default_rng(42)
    order_date = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 330, n), unit="D")
    distance = rng.integers(50, 2000, n)
    weight = rng.uniform(1, 500, n).round(1)
    mode = rng.choice(["Road", "Rail", "Air"], n, p=[0.6, 0.25, 0.15])

    speed = pd.Series(mode).map({"Road": 400, "Rail": 500, "Air": 1500}).to_numpy()
    rate = pd.Series(mode).map({"Road": 0.8, "Rail": 0.6, "Air": 2.5}).to_numpy()
    promised = np.ceil(distance / speed).astype(int) + 1
    actual = np.maximum(1, promised + rng.integers(-1, 3, n))

    pd.DataFrame({
        "shipment_id": np.arange(1001, 1001 + n),
        "order_date": order_date,
        "warehouse": rng.choice(["Hyderabad", "Mumbai", "Delhi", "Chennai"], n),
        "mode": mode,
        "distance_km": distance,
        "weight_kg": weight,
        "promised_days": promised,
        "actual_days": actual,
        "cost_inr": (200 + distance * rate * 2 + weight * 5).round(2),
    }).to_csv(path, index=False)


def load_and_clean(path):
    df = pd.read_csv(path, parse_dates=["order_date"])
    df = df.drop_duplicates(subset="shipment_id").dropna()
    df = df[(df["distance_km"] > 0) & (df["cost_inr"] > 0)].copy()
    df["delay_days"] = (df["actual_days"] - df["promised_days"]).clip(lower=0)
    df["on_time"] = df["delay_days"] == 0
    df["cost_per_km"] = df["cost_inr"] / df["distance_km"]
    df["month"] = df["order_date"].dt.to_period("M").astype(str)
    return df


def analyse(df):
    print("=== OVERALL KPIs ===")
    print(f"Total shipments   : {len(df)}")
    print(f"On-time delivery  : {df['on_time'].mean():.1%}")
    print(f"Avg delivery time : {df['actual_days'].mean():.2f} days")
    print(f"Total cost        : Rs {df['cost_inr'].sum():,.0f}")
    print(f"Avg cost/shipment : Rs {df['cost_inr'].mean():,.0f}")

    summaries = {}
    for column in ["mode", "warehouse"]:
        summaries[column] = df.groupby(column).agg(
            shipments=("shipment_id", "count"),
            on_time_pct=("on_time", "mean"),
            avg_cost=("cost_inr", "mean"),
            avg_cost_per_km=("cost_per_km", "mean"),
        )
        summaries[column]["on_time_pct"] *= 100
        print(f"\n=== BY {column.upper()} ===")
        print(summaries[column].round(2))
    return summaries


def make_charts(df, summaries):
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))

    df.groupby("month").size().plot(ax=ax[0, 0], marker="o", title="Shipments per month")
    summaries["mode"]["avg_cost"].plot.bar(ax=ax[0, 1], title="Average cost by mode (Rs)", rot=0)
    summaries["warehouse"]["on_time_pct"].plot.bar(ax=ax[1, 0], title="On-time % by warehouse", rot=0)
    ax[1, 1].scatter(df["distance_km"], df["cost_inr"], s=10, alpha=0.5)
    ax[1, 1].set(title="Distance vs cost", xlabel="Distance (km)", ylabel="Cost (Rs)")

    plt.tight_layout()
    plt.savefig("logistics_dashboard.png", dpi=150)
    plt.show()


def main():
    if not os.path.exists(DATA_FILE):
        create_sample_data(DATA_FILE)
        print(f"Sample data created: {DATA_FILE}\n")

    df = load_and_clean(DATA_FILE)
    summaries = analyse(df)
    make_charts(df, summaries)
    df.to_csv("cleaned_shipments.csv", index=False)
    print("\nSaved: logistics_dashboard.png, cleaned_shipments.csv")


if __name__ == "__main__":
    main()
