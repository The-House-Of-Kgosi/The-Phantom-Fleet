"""
src/auxiliary.py
----------------
Auxiliary fraud signal detection.

Checks that don't fit neatly into fuel or route modules:
  1. Excessive idling      — ignition-on + zero speed for extended periods
  2. Private use detection — movement on non-working days / outside roster
  3. Speed anomaly         — sustained speeds indicating personal highway use
  4. Weekend movement      — significant activity on weekends without authorisation

These signals have lower individual weight but contribute to the composite
risk score and serve as corroborating evidence alongside fuel and route flags.
"""

import numpy as np
import pandas as pd


DEFAULT_CONFIG = {
    "idle_threshold_minutes":    30,    # Minutes of zero-speed with ignition on = flag
    "private_use_weekend_km":    20,    # GPS km on weekend before flagging private use
    "speed_anomaly_kmh":         130,   # Speed above which personal highway use suspected
    "speed_anomaly_count":       5,     # Pings above speed threshold to trigger flag
    "min_speed_moving":          5.0,
}

FLAG_WEIGHTS = {
    "flag_excessive_idling":   15,
    "flag_private_use":        25,
    "flag_speed_anomaly":      10,
}


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def run(gps_df: pd.DataFrame, config: dict = None) -> pd.DataFrame:
    """
    Run auxiliary fraud checks against GPS data.

    Returns one row per vehicle with flag counts and auxiliary_risk_score.
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    print("  [Aux] Running excessive idling check...")
    idling = _check_excessive_idling(gps_df, cfg)

    print("  [Aux] Running private use detection...")
    private = _check_private_use(gps_df, cfg)

    print("  [Aux] Running speed anomaly check...")
    speed = _check_speed_anomaly(gps_df, cfg)

    result = _merge_and_score([idling, private, speed])
    return result


# ---------------------------------------------------------------------------
# Detection checks
# ---------------------------------------------------------------------------

def _check_excessive_idling(gps_df, cfg) -> pd.DataFrame:
    """
    Find periods where the vehicle is stationary (speed < threshold)
    with ignition on, sustained for longer than the idle threshold.
    """
    idle_threshold = cfg["idle_threshold_minutes"]
    min_speed = cfg["min_speed_moving"]

    records = []
    for vehicle_id, group in gps_df.groupby("vehicle_id"):
        group = group.sort_values("timestamp").reset_index(drop=True)
        group["is_idle"] = (group["speed_kmh"] < min_speed) & group["ignition"]
        group["idle_group"] = (group["is_idle"] != group["is_idle"].shift()).cumsum()

        idle_periods = group[group["is_idle"]].groupby("idle_group")
        n_excessive = 0
        total_idle_minutes = 0

        for _, period in idle_periods:
            if len(period) < 2:
                continue
            duration_min = (
                (period["timestamp"].max() - period["timestamp"].min()).total_seconds() / 60
            )
            if duration_min > idle_threshold:
                n_excessive += 1
                total_idle_minutes += duration_min

        records.append({
            "vehicle_id":              vehicle_id,
            "n_flag_excessive_idling": n_excessive,
            "total_idle_minutes":      round(total_idle_minutes, 1),
        })

    return pd.DataFrame(records)


def _check_private_use(gps_df, cfg) -> pd.DataFrame:
    """
    Detect weekend movement above a distance threshold — indicative of
    personal vehicle use outside authorised working hours.
    """
    weekend_km_threshold = cfg["private_use_weekend_km"]
    min_speed = cfg["min_speed_moving"]

    gps = gps_df.copy()
    gps["is_weekend"] = gps["timestamp"].dt.dayofweek >= 5  # Sat=5, Sun=6
    gps["date"] = gps["timestamp"].dt.date

    records = []
    for vehicle_id, group in gps.groupby("vehicle_id"):
        weekend_pings = group[group["is_weekend"] & (group["speed_kmh"] > min_speed)]

        if weekend_pings.empty:
            records.append({"vehicle_id": vehicle_id, "n_flag_private_use": 0})
            continue

        # Approximate km driven on weekends via ping count × avg speed × interval estimate
        # (crude but sufficient for anomaly scoring; proper integration in GPS trace)
        weekend_days = weekend_pings["date"].nunique()
        n_flag = 0
        for date, day_group in weekend_pings.groupby("date"):
            # Estimate distance: assume 5-minute ping intervals
            approx_km = day_group["speed_kmh"].mean() * (len(day_group) * 5 / 60)
            if approx_km > weekend_km_threshold:
                n_flag += 1

        records.append({
            "vehicle_id":        vehicle_id,
            "n_flag_private_use": n_flag,
            "weekend_active_days": weekend_days,
        })

    return pd.DataFrame(records)


def _check_speed_anomaly(gps_df, cfg) -> pd.DataFrame:
    """
    Flag vehicles with a sustained number of pings above a high speed
    threshold — potentially indicating personal highway use.
    """
    speed_threshold = cfg["speed_anomaly_kmh"]
    count_threshold = cfg["speed_anomaly_count"]

    records = []
    for vehicle_id, group in gps_df.groupby("vehicle_id"):
        n_high_speed = (group["speed_kmh"] > speed_threshold).sum()
        records.append({
            "vehicle_id":          vehicle_id,
            "n_flag_speed_anomaly": 1 if n_high_speed >= count_threshold else 0,
            "high_speed_pings":    int(n_high_speed),
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Merge and score
# ---------------------------------------------------------------------------

def _merge_and_score(flag_dfs: list) -> pd.DataFrame:
    result = None
    for df in flag_dfs:
        if df.empty or "vehicle_id" not in df.columns:
            continue
        result = df if result is None else result.merge(df, on="vehicle_id", how="outer")

    if result is None or result.empty:
        return pd.DataFrame()

    result = result.fillna(0)

    score = pd.Series(0.0, index=result.index)
    for flag_col, weight in FLAG_WEIGHTS.items():
        n_col = f"n_{flag_col}"
        if n_col in result.columns:
            normalised = result[n_col].clip(upper=10) / 10
            score += normalised * weight

    result["auxiliary_risk_score"] = score.round(1).clip(0, 100)
    return result.sort_values("auxiliary_risk_score", ascending=False).reset_index(drop=True)
