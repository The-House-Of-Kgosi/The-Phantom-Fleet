"""
src/fuel_engine.py
------------------
Fuel anomaly detection engine.

Runs six detection checks against fuel transaction data:
  1. Ghost fill-up      — litres claimed exceeds tank capacity
  2. Rapid re-fill      — fill-up too soon after the previous one
  3. Location mismatch  — station GPS far from vehicle GPS at time of fill-up
  4. Duplicate txn      — same transaction ID used more than once
  5. Efficiency anomaly — litres/100km outside expected range for vehicle class
  6. After-hours        — fill-up outside working hours

Each check adds a boolean flag column and a severity score (0–100).
Final output is a DataFrame with one row per vehicle summarising
all fuel-related anomaly signals.
"""

import math

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Constants and configuration (override via CONFIG dict in run_pipeline.py)
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "min_fill_gap_hours":   4,      # Hours before tank can meaningfully deplete
    "location_mismatch_km": 5.0,    # Max acceptable distance (km) between vehicle and station
    "work_hours_start":     5,      # 05:00
    "work_hours_end":       20,     # 20:00
    "efficiency_bounds": {          # Litres per 100km — (min, max) by fleet category
        "light":  (6,  20),
        "heavy":  (18, 50),
        "tanker": (22, 60),
    },
    "z_score_threshold":    2.5,    # Z-score to flag efficiency anomaly
}

# Scoring weights: how much each flag contributes to the fuel risk score
FLAG_WEIGHTS = {
    "flag_ghost_fillup":    25,
    "flag_rapid_refill":    20,
    "flag_location_mismatch": 22,
    "flag_duplicate_txn":   18,
    "flag_efficiency_anomaly": 10,
    "flag_after_hours":     5,
}


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def run(fuel_df: pd.DataFrame, vehicles_df: pd.DataFrame,
        gps_df: pd.DataFrame, config: dict = None) -> pd.DataFrame:
    """
    Run all fuel anomaly checks.

    Parameters
    ----------
    fuel_df     : DataFrame from ingest.load_fuel_transactions()
    vehicles_df : DataFrame from ingest.load_vehicles()
    gps_df      : DataFrame from ingest.load_gps_traces()
    config      : Optional config dict overriding DEFAULT_CONFIG

    Returns
    -------
    DataFrame with one row per vehicle containing:
      - count of flagged transactions per check
      - per-flag proportions
      - composite fuel_risk_score (0–100)
      - flagged_transactions list (for report generation)
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    df = fuel_df.copy()

    # Attach vehicle metadata
    df = df.merge(
        vehicles_df[["tank_capacity_litres", "fleet_category"]],
        left_on="vehicle_id", right_index=True, how="left"
    )

    print("  [Fuel] Running ghost fill-up check...")
    df = _check_ghost_fillup(df)

    print("  [Fuel] Running rapid re-fill check...")
    df = _check_rapid_refill(df, cfg["min_fill_gap_hours"])

    print("  [Fuel] Running location mismatch check...")
    df = _check_location_mismatch(df, gps_df, cfg["location_mismatch_km"])

    print("  [Fuel] Running duplicate transaction check...")
    df = _check_duplicate_txn(df)

    print("  [Fuel] Running fuel efficiency anomaly check...")
    df = _check_efficiency_anomaly(df, cfg["efficiency_bounds"], cfg["z_score_threshold"])

    print("  [Fuel] Running after-hours check...")
    df = _check_after_hours(df, cfg["work_hours_start"], cfg["work_hours_end"])

    results = _aggregate_by_vehicle(df)
    return results


# ---------------------------------------------------------------------------
# Detection checks
# ---------------------------------------------------------------------------

def _check_ghost_fillup(df: pd.DataFrame) -> pd.DataFrame:
    """Flag transactions where litres claimed > tank capacity."""
    df["flag_ghost_fillup"] = df["litres"] > df["tank_capacity_litres"]
    df["ghost_excess_litres"] = (df["litres"] - df["tank_capacity_litres"]).clip(lower=0)
    return df


def _check_rapid_refill(df: pd.DataFrame, min_gap_hours: float) -> pd.DataFrame:
    """
    Flag fill-ups where the gap from the previous fill-up is shorter than
    the minimum time needed to meaningfully deplete the tank.
    """
    df = df.sort_values(["vehicle_id", "timestamp"])
    df["prev_timestamp"] = df.groupby("vehicle_id")["timestamp"].shift(1)
    df["hours_since_last"] = (
        (df["timestamp"] - df["prev_timestamp"]).dt.total_seconds() / 3600
    )
    df["flag_rapid_refill"] = (
        df["hours_since_last"].notna()
        & (df["hours_since_last"] < min_gap_hours)
    )
    return df


def _check_location_mismatch(df: pd.DataFrame, gps_df: pd.DataFrame,
                              threshold_km: float) -> pd.DataFrame:
    """
    For each fill-up, find the closest GPS ping within ±15 minutes and
    check whether the vehicle was near the station at that time.
    """
    if gps_df.empty:
        df["flag_location_mismatch"] = False
        df["mismatch_distance_km"] = 0.0
        return df

    # Build a lookup: vehicle_id → list of (timestamp, lat, lon)
    gps_lookup = (
        gps_df[["vehicle_id", "timestamp", "lat", "lon"]]
        .sort_values(["vehicle_id", "timestamp"])
    )

    distances = []
    for _, row in df.iterrows():
        vehicle_pings = gps_lookup[gps_lookup["vehicle_id"] == row["vehicle_id"]]
        if vehicle_pings.empty:
            distances.append(None)
            continue

        window = vehicle_pings[
            (vehicle_pings["timestamp"] >= row["timestamp"] - pd.Timedelta(minutes=15))
            & (vehicle_pings["timestamp"] <= row["timestamp"] + pd.Timedelta(minutes=15))
        ]
        if window.empty:
            distances.append(None)
            continue

        min_dist = window.apply(
            lambda r: _haversine(row["station_lat"], row["station_lon"],
                                 r["lat"], r["lon"]),
            axis=1
        ).min()
        distances.append(round(min_dist, 2))

    df["mismatch_distance_km"] = distances
    df["flag_location_mismatch"] = (
        df["mismatch_distance_km"].notna()
        & (df["mismatch_distance_km"] > threshold_km)
    )
    return df


def _check_duplicate_txn(df: pd.DataFrame) -> pd.DataFrame:
    """Flag transaction IDs that appear more than once."""
    counts = df["transaction_id"].value_counts()
    duplicated_ids = set(counts[counts > 1].index)
    df["flag_duplicate_txn"] = df["transaction_id"].isin(duplicated_ids)
    return df


def _check_efficiency_anomaly(df: pd.DataFrame, efficiency_bounds: dict,
                               z_threshold: float) -> pd.DataFrame:
    """
    Flag vehicles whose fuel efficiency (litres/100km) is anomalous.
    Uses Z-score within each fleet category.
    Requires consecutive odometer readings to compute km travelled.
    """
    df = df.sort_values(["vehicle_id", "timestamp"])
    df["prev_odometer"] = df.groupby("vehicle_id")["odometer_km"].shift(1)
    df["km_since_last"]  = (df["odometer_km"] - df["prev_odometer"]).clip(lower=0)
    df["litres_per_100km"] = np.where(
        df["km_since_last"] > 5,
        df["litres"] / df["km_since_last"] * 100,
        np.nan,
    )

    df["flag_efficiency_anomaly"] = False
    for category, (lo, hi) in efficiency_bounds.items():
        mask = df["fleet_category"] == category
        subset = df.loc[mask, "litres_per_100km"].dropna()
        if len(subset) < 5:
            continue
        z_scores = np.abs(stats.zscore(subset, nan_policy="omit"))
        anomaly_idx = subset.index[z_scores > z_threshold]
        df.loc[anomaly_idx, "flag_efficiency_anomaly"] = True

    return df


def _check_after_hours(df: pd.DataFrame, start_hour: int, end_hour: int) -> pd.DataFrame:
    """Flag fill-ups that occur outside normal working hours."""
    hour = df["timestamp"].dt.hour
    df["flag_after_hours"] = ~hour.between(start_hour, end_hour)
    return df


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _aggregate_by_vehicle(df: pd.DataFrame) -> pd.DataFrame:
    """Roll up transaction-level flags to vehicle-level summary."""
    flag_cols = [c for c in df.columns if c.startswith("flag_")]

    agg = df.groupby("vehicle_id").agg(
        total_transactions=("transaction_id", "count"),
        total_litres=("litres", "sum"),
        total_spend_zar=("cost_zar", "sum"),
        **{f"n_{fc}": (fc, "sum") for fc in flag_cols}
    ).reset_index()

    # Proportions
    for fc in flag_cols:
        agg[f"pct_{fc}"] = (agg[f"n_{fc}"] / agg["total_transactions"]).round(4)

    # Composite fuel risk score (0–100)
    score = pd.Series(0.0, index=agg.index)
    for fc, weight in FLAG_WEIGHTS.items():
        if f"pct_{fc}" in agg.columns:
            # Contribution = proportion of flagged txns × weight, capped at weight
            score += (agg[f"pct_{fc}"].clip(upper=1.0) * weight)

    agg["fuel_risk_score"] = score.round(1).clip(0, 100)

    return agg.sort_values("fuel_risk_score", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _haversine(lat1, lon1, lat2, lon2) -> float:
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1))
         * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
