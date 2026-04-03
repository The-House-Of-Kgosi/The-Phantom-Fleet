"""
src/route_engine.py
-------------------
Route integrity and GPS anomaly detection engine.

Checks:
  1. Route deviation score   — actual GPS trace vs planned route waypoints
  2. Unauthorised stops      — dwell time above threshold during working hours
  3. After-hours movement    — vehicle active outside working hours
  4. Mileage consistency     — GPS-derived km vs odometer-reported km
  5. Detour clustering       — repeated deviation centroids (personal errand pattern)
"""

import math
from collections import defaultdict

import numpy as np
import pandas as pd


DEFAULT_CONFIG = {
    "deviation_threshold_km":  3.0,    # Max acceptable deviation from planned route
    "unauthorised_stop_min":   20,     # Minutes before a stop is flagged
    "after_hours_start":       19,     # 19:00
    "after_hours_end":         5,      # 05:00
    "mileage_tolerance_pct":   0.15,   # 15% tolerance between GPS and odometer km
    "min_speed_moving":        5.0,    # km/h — below this = stationary
    "detour_cluster_radius_km": 1.0,   # Radius to cluster repeated deviation points
}

FLAG_WEIGHTS = {
    "flag_route_deviation":     30,
    "flag_unauthorised_stop":   22,
    "flag_after_hours_movement": 18,
    "flag_mileage_inconsistency": 20,
    "flag_repeated_detour":     10,
}


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def run(gps_df: pd.DataFrame, routes_df: pd.DataFrame,
        fuel_df: pd.DataFrame, config: dict = None) -> pd.DataFrame:
    """
    Run all route and GPS anomaly checks.

    Returns one row per vehicle with flag counts and route_risk_score.
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    print("  [Route] Running route deviation check...")
    deviation_flags = _check_route_deviation(gps_df, routes_df, cfg)

    print("  [Route] Running unauthorised stop check...")
    stop_flags = _check_unauthorised_stops(gps_df, cfg)

    print("  [Route] Running after-hours movement check...")
    afterhours_flags = _check_after_hours_movement(gps_df, cfg)

    print("  [Route] Running mileage consistency check...")
    mileage_flags = _check_mileage_consistency(gps_df, fuel_df, cfg)

    print("  [Route] Running repeated detour check...")
    detour_flags = _check_repeated_detours(gps_df, routes_df, cfg)

    results = _merge_and_score([
        deviation_flags,
        stop_flags,
        afterhours_flags,
        mileage_flags,
        detour_flags,
    ])
    return results


# ---------------------------------------------------------------------------
# Detection checks
# ---------------------------------------------------------------------------

def _check_route_deviation(gps_df, routes_df, cfg) -> pd.DataFrame:
    """
    For each assigned route, compute the mean minimum distance between
    actual GPS pings and planned waypoints. Flag where mean > threshold.
    """
    threshold = cfg["deviation_threshold_km"]
    records = []

    for _, route in routes_df.iterrows():
        vehicle_id = route["vehicle_id"]
        date = pd.Timestamp(route["date"])
        waypoints = route["waypoints"]  # list of {lat, lon} dicts

        if not waypoints:
            continue

        wp_coords = [(wp["lat"], wp["lon"]) for wp in waypoints]

        # GPS pings for this vehicle on this date
        day_pings = gps_df[
            (gps_df["vehicle_id"] == vehicle_id)
            & (gps_df["timestamp"].dt.date == date.date())
        ]

        if day_pings.empty:
            continue

        # For each GPS ping, find minimum distance to any waypoint
        min_dists = day_pings.apply(
            lambda row: min(
                _haversine(row["lat"], row["lon"], wp[0], wp[1])
                for wp in wp_coords
            ),
            axis=1,
        )

        mean_dev = min_dists.mean()
        max_dev  = min_dists.max()
        flagged  = mean_dev > threshold

        records.append({
            "vehicle_id":          vehicle_id,
            "route_id":            route["route_id"],
            "mean_deviation_km":   round(mean_dev, 3),
            "max_deviation_km":    round(max_dev, 3),
            "flag_route_deviation": flagged,
        })

    if not records:
        return pd.DataFrame(columns=["vehicle_id", "n_flag_route_deviation"])

    df = pd.DataFrame(records)
    out = df.groupby("vehicle_id").agg(
        n_routes_checked=("route_id", "count"),
        n_flag_route_deviation=("flag_route_deviation", "sum"),
        avg_deviation_km=("mean_deviation_km", "mean"),
    ).reset_index()
    out["pct_flag_route_deviation"] = (
        out["n_flag_route_deviation"] / out["n_routes_checked"]
    ).round(4)
    return out


def _check_unauthorised_stops(gps_df, cfg) -> pd.DataFrame:
    """
    Detect periods where the vehicle is stationary (speed < threshold)
    with ignition on for longer than the configured threshold.
    """
    stop_min    = cfg["unauthorised_stop_min"]
    min_speed   = cfg["min_speed_moving"]
    ah_start    = cfg["after_hours_start"]
    ah_end      = cfg["after_hours_end"]

    records = []
    for vehicle_id, group in gps_df.groupby("vehicle_id"):
        group = group.sort_values("timestamp")
        group["is_stationary"] = (
            (group["speed_kmh"] < min_speed) & (group["ignition"])
        )

        # Identify consecutive stationary runs
        group["stop_group"] = (
            group["is_stationary"] != group["is_stationary"].shift()
        ).cumsum()

        stop_groups = group[group["is_stationary"]].groupby("stop_group")
        n_unauth = 0

        for _, sg in stop_groups:
            if len(sg) < 2:
                continue
            duration_min = (
                (sg["timestamp"].max() - sg["timestamp"].min()).total_seconds() / 60
            )
            # Only flag during working hours (outside working hours is already flagged separately)
            hour = sg["timestamp"].iloc[0].hour
            in_work_hours = ah_end <= hour < ah_start
            if duration_min > stop_min and in_work_hours:
                n_unauth += 1

        records.append({
            "vehicle_id":             vehicle_id,
            "n_flag_unauthorised_stop": n_unauth,
        })

    return pd.DataFrame(records)


def _check_after_hours_movement(gps_df, cfg) -> pd.DataFrame:
    """Count days where the vehicle was active after hours."""
    ah_start = cfg["after_hours_start"]
    ah_end   = cfg["after_hours_end"]

    gps = gps_df.copy()
    gps["hour"] = gps["timestamp"].dt.hour
    gps["date"] = gps["timestamp"].dt.date

    # After hours = hour >= ah_start OR hour < ah_end
    gps["is_after_hours"] = (gps["hour"] >= ah_start) | (gps["hour"] < ah_end)
    gps["is_moving"] = gps["speed_kmh"] > cfg["min_speed_moving"]

    flagged = (
        gps[gps["is_after_hours"] & gps["is_moving"]]
        .groupby("vehicle_id")["date"]
        .nunique()
        .reset_index()
        .rename(columns={"date": "n_flag_after_hours_movement"})
    )
    return flagged


def _check_mileage_consistency(gps_df, fuel_df, cfg) -> pd.DataFrame:
    """
    Compare km driven (derived from GPS traces via Haversine summation)
    vs km derived from odometer readings in fuel transactions.
    Flag vehicles where discrepancy exceeds tolerance.
    """
    tolerance = cfg["mileage_tolerance_pct"]

    # GPS-derived distance per vehicle
    gps_dist = {}
    for vehicle_id, group in gps_df.groupby("vehicle_id"):
        group = group.sort_values("timestamp")
        lats = group["lat"].values
        lons = group["lon"].values
        total_km = sum(
            _haversine(lats[i], lons[i], lats[i + 1], lons[i + 1])
            for i in range(len(lats) - 1)
        )
        gps_dist[vehicle_id] = round(total_km, 1)

    # Odometer-derived distance per vehicle
    odo_dist = {}
    for vehicle_id, group in fuel_df.groupby("vehicle_id"):
        group = group.sort_values("timestamp")
        odo_range = group["odometer_km"].max() - group["odometer_km"].min()
        odo_dist[vehicle_id] = round(max(odo_range, 0), 1)

    records = []
    for vid in set(gps_dist) | set(odo_dist):
        gps_km = gps_dist.get(vid, 0)
        odo_km = odo_dist.get(vid, 0)
        if odo_km == 0:
            continue
        discrepancy = abs(gps_km - odo_km) / odo_km
        records.append({
            "vehicle_id":              vid,
            "gps_km":                  gps_km,
            "odo_km":                  odo_km,
            "mileage_discrepancy_pct": round(discrepancy, 4),
            "flag_mileage_inconsistency": discrepancy > tolerance,
        })

    if not records:
        return pd.DataFrame(columns=["vehicle_id", "n_flag_mileage_inconsistency"])

    df = pd.DataFrame(records)
    df["n_flag_mileage_inconsistency"] = df["flag_mileage_inconsistency"].astype(int)
    return df[["vehicle_id", "n_flag_mileage_inconsistency", "mileage_discrepancy_pct"]]


def _check_repeated_detours(gps_df, routes_df, cfg) -> pd.DataFrame:
    """
    Look for vehicles that repeatedly deviate to the same geographic area —
    a signature of personal errand use (e.g. repeated stops near a home or
    a specific commercial address).
    """
    cluster_radius = cfg["detour_cluster_radius_km"]
    deviation_km   = cfg["deviation_threshold_km"]
    records        = []

    for vehicle_id, gps_group in gps_df.groupby("vehicle_id"):
        vehicle_routes = routes_df[routes_df["vehicle_id"] == vehicle_id]
        if vehicle_routes.empty:
            continue

        deviation_points = []

        for _, route in vehicle_routes.iterrows():
            wp = route["waypoints"]
            if not wp:
                continue
            wp_coords = [(w["lat"], w["lon"]) for w in wp]
            date = pd.Timestamp(route["date"]).date()

            day_pings = gps_group[gps_group["timestamp"].dt.date == date]
            for _, ping in day_pings.iterrows():
                min_dist = min(
                    _haversine(ping["lat"], ping["lon"], w[0], w[1])
                    for w in wp_coords
                )
                if min_dist > deviation_km:
                    deviation_points.append((ping["lat"], ping["lon"]))

        if len(deviation_points) < 3:
            records.append({"vehicle_id": vehicle_id, "n_flag_repeated_detour": 0})
            continue

        # Naive cluster count: count how many deviation points fall within
        # cluster_radius of any other deviation point (greedy clustering)
        clustered = _count_clusters(deviation_points, cluster_radius)
        flagged = 1 if clustered >= 2 else 0
        records.append({"vehicle_id": vehicle_id, "n_flag_repeated_detour": flagged})

    return pd.DataFrame(records) if records else pd.DataFrame(
        columns=["vehicle_id", "n_flag_repeated_detour"]
    )


# ---------------------------------------------------------------------------
# Merge and score
# ---------------------------------------------------------------------------

def _merge_and_score(flag_dfs: list) -> pd.DataFrame:
    """Merge all flag DataFrames on vehicle_id and compute route_risk_score."""
    result = None
    for df in flag_dfs:
        if df.empty or "vehicle_id" not in df.columns:
            continue
        if result is None:
            result = df
        else:
            result = result.merge(df, on="vehicle_id", how="outer")

    if result is None or result.empty:
        return pd.DataFrame()

    result = result.fillna(0)

    # Compute composite route risk score
    score = pd.Series(0.0, index=result.index)
    for flag_col, weight in FLAG_WEIGHTS.items():
        n_col = f"n_{flag_col}"
        if n_col in result.columns:
            # Normalise: cap contribution at weight
            normalised = result[n_col].clip(upper=10) / 10
            score += normalised * weight

    result["route_risk_score"] = score.round(1).clip(0, 100)
    return result.sort_values("route_risk_score", ascending=False).reset_index(drop=True)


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


def _count_clusters(points, radius_km) -> int:
    """Count how many distinct geographic clusters exist in a list of (lat, lon) tuples."""
    if not points:
        return 0
    assigned = [-1] * len(points)
    cluster_id = 0
    for i, p in enumerate(points):
        if assigned[i] != -1:
            continue
        assigned[i] = cluster_id
        for j in range(i + 1, len(points)):
            if assigned[j] == -1:
                if _haversine(p[0], p[1], points[j][0], points[j][1]) <= radius_km:
                    assigned[j] = cluster_id
        cluster_id += 1
    return cluster_id
