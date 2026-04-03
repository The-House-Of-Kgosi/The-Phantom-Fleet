"""
src/ingest.py
-------------
Data loading, schema validation, and type coercion for all input datasets.

All pipeline modules import from here — never read raw CSVs directly
in the detection engines.
"""

import json
import os
import sys
from datetime import datetime

import pandas as pd


# ---------------------------------------------------------------------------
# Schema definitions
# ---------------------------------------------------------------------------

VEHICLE_SCHEMA = {
    "vehicle_id":           str,
    "make":                 str,
    "model":                str,
    "year":                 int,
    "tank_capacity_litres": float,
    "fleet_category":       str,
    "assigned_driver":      str,
    "home_depot":           str,
}

FUEL_SCHEMA = {
    "transaction_id": str,
    "vehicle_id":     str,
    "timestamp":      str,      # parsed to datetime below
    "litres":         float,
    "cost_zar":       float,
    "station_name":   str,
    "station_lat":    float,
    "station_lon":    float,
    "odometer_km":    float,
}

GPS_SCHEMA = {
    "vehicle_id": str,
    "timestamp":  str,
    "lat":        float,
    "lon":        float,
    "speed_kmh":  float,
    "ignition":   bool,
}

ROUTE_SCHEMA = {
    "route_id":              str,
    "vehicle_id":            str,
    "date":                  str,
    "origin":                str,
    "destination":           str,
    "waypoints":             str,   # JSON string
    "expected_km":           float,
    "expected_duration_min": int,
}

VALID_FLEET_CATEGORIES = {"light", "heavy", "tanker"}


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_vehicles(path: str = "data/raw/vehicles.csv") -> pd.DataFrame:
    """Load and validate vehicle master data."""
    _check_file(path)
    df = pd.read_csv(path, dtype=str)
    _check_columns(df, VEHICLE_SCHEMA, path)

    df["year"]                 = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df["tank_capacity_litres"] = pd.to_numeric(df["tank_capacity_litres"], errors="coerce")

    invalid_cats = ~df["fleet_category"].isin(VALID_FLEET_CATEGORIES)
    if invalid_cats.any():
        bad = df.loc[invalid_cats, "vehicle_id"].tolist()
        _warn(f"Unknown fleet_category for vehicles: {bad[:5]}")

    n_before = len(df)
    df = df.dropna(subset=["vehicle_id", "tank_capacity_litres"])
    _log_drop(n_before, len(df), "vehicles")

    df = df.set_index("vehicle_id")
    return df


def load_fuel_transactions(path: str = "data/raw/fuel_transactions.csv") -> pd.DataFrame:
    """Load and validate fuel transaction data."""
    _check_file(path)
    df = pd.read_csv(path, dtype=str)
    _check_columns(df, FUEL_SCHEMA, path)

    df["timestamp"]   = pd.to_datetime(df["timestamp"], errors="coerce")
    df["litres"]      = pd.to_numeric(df["litres"],      errors="coerce")
    df["cost_zar"]    = pd.to_numeric(df["cost_zar"],    errors="coerce")
    df["station_lat"] = pd.to_numeric(df["station_lat"], errors="coerce")
    df["station_lon"] = pd.to_numeric(df["station_lon"], errors="coerce")
    df["odometer_km"] = pd.to_numeric(df["odometer_km"], errors="coerce")

    n_before = len(df)
    df = df.dropna(subset=["transaction_id", "vehicle_id", "timestamp", "litres"])
    _log_drop(n_before, len(df), "fuel transactions")

    df = df.sort_values(["vehicle_id", "timestamp"]).reset_index(drop=True)
    return df


def load_gps_traces(path: str = "data/raw/gps_traces.csv") -> pd.DataFrame:
    """Load and validate GPS trace data."""
    _check_file(path)
    df = pd.read_csv(path, dtype=str)
    _check_columns(df, GPS_SCHEMA, path)

    df["timestamp"]  = pd.to_datetime(df["timestamp"], errors="coerce")
    df["lat"]        = pd.to_numeric(df["lat"],        errors="coerce")
    df["lon"]        = pd.to_numeric(df["lon"],        errors="coerce")
    df["speed_kmh"]  = pd.to_numeric(df["speed_kmh"],  errors="coerce")
    df["ignition"]   = df["ignition"].map(
        {"True": True, "False": False, "1": True, "0": False}
    ).fillna(False)

    n_before = len(df)
    df = df.dropna(subset=["vehicle_id", "timestamp", "lat", "lon"])
    _log_drop(n_before, len(df), "GPS pings")

    df = df.sort_values(["vehicle_id", "timestamp"]).reset_index(drop=True)
    return df


def load_route_assignments(path: str = "data/raw/route_assignments.csv") -> pd.DataFrame:
    """Load and validate route assignment data."""
    _check_file(path)
    df = pd.read_csv(path, dtype=str)
    _check_columns(df, ROUTE_SCHEMA, path)

    df["date"]                  = pd.to_datetime(df["date"], errors="coerce")
    df["expected_km"]           = pd.to_numeric(df["expected_km"],           errors="coerce")
    df["expected_duration_min"] = pd.to_numeric(df["expected_duration_min"], errors="coerce")

    # Parse waypoints JSON
    def parse_wp(raw):
        try:
            return json.loads(raw)
        except Exception:
            return []

    df["waypoints"] = df["waypoints"].apply(parse_wp)

    n_before = len(df)
    df = df.dropna(subset=["route_id", "vehicle_id", "date"])
    _log_drop(n_before, len(df), "route assignments")

    return df


def load_ground_truth(path: str = "data/raw/fraud_ground_truth.csv") -> dict:
    """Load fraud ground truth labels (for evaluation only)."""
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    return {
        row["vehicle_id"]: set(row["fraud_types"].split("|"))
        for _, row in df.iterrows()
    }


def load_all(raw_dir: str = "data/raw") -> dict:
    """Load all datasets in one call."""
    return {
        "vehicles":  load_vehicles(os.path.join(raw_dir, "vehicles.csv")),
        "fuel":      load_fuel_transactions(os.path.join(raw_dir, "fuel_transactions.csv")),
        "gps":       load_gps_traces(os.path.join(raw_dir, "gps_traces.csv")),
        "routes":    load_route_assignments(os.path.join(raw_dir, "route_assignments.csv")),
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _check_file(path):
    if not os.path.exists(path):
        print(f"[ERROR] File not found: {path}")
        print("        Run simulate_data.py first to generate input data.")
        sys.exit(1)


def _check_columns(df, schema, path):
    missing = [c for c in schema if c not in df.columns]
    if missing:
        print(f"[ERROR] {path} is missing columns: {missing}")
        sys.exit(1)


def _warn(msg):
    print(f"[WARN]  {msg}")


def _log_drop(n_before, n_after, label):
    dropped = n_before - n_after
    if dropped:
        print(f"[INFO]  Dropped {dropped} invalid rows from {label}")
