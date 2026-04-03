"""
tests/test_fuel_engine.py
--------------------------
Unit tests for the fuel anomaly detection engine.
Run with: pytest tests/
"""

import sys
import os
import math
import pytest
import pandas as pd
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import fuel_engine


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_vehicle(tank=80.0, category="light"):
    return pd.DataFrame([{
        "vehicle_id":           "GP 01 TST",
        "tank_capacity_litres": tank,
        "fleet_category":       category,
    }]).set_index("vehicle_id")


def make_txn(vehicle_id, timestamp, litres, odometer,
             station_lat=-26.1073, station_lon=28.0567,
             txn_id=None):
    return {
        "transaction_id": txn_id or f"TXN-{id(timestamp)}",
        "vehicle_id":     vehicle_id,
        "timestamp":      timestamp,
        "litres":         litres,
        "cost_zar":       litres * 22.5,
        "station_name":   "Test Station",
        "station_lat":    station_lat,
        "station_lon":    station_lon,
        "odometer_km":    odometer,
    }


# ---------------------------------------------------------------------------
# Ghost fill-up
# ---------------------------------------------------------------------------

class TestGhostFillup:
    def test_normal_fillup_not_flagged(self):
        veh = make_vehicle(tank=80.0)
        fuel = pd.DataFrame([make_txn("GP 01 TST", datetime(2024,1,1,8,0), 60.0, 10000)])
        result = fuel_engine._check_ghost_fillup(
            fuel.merge(veh[["tank_capacity_litres","fleet_category"]], left_on="vehicle_id", right_index=True)
        )
        assert not result["flag_ghost_fillup"].any()

    def test_ghost_fillup_flagged(self):
        veh = make_vehicle(tank=80.0)
        fuel = pd.DataFrame([make_txn("GP 01 TST", datetime(2024,1,1,8,0), 95.0, 10000)])
        result = fuel_engine._check_ghost_fillup(
            fuel.merge(veh[["tank_capacity_litres","fleet_category"]], left_on="vehicle_id", right_index=True)
        )
        assert result["flag_ghost_fillup"].all()

    def test_exact_capacity_not_flagged(self):
        veh = make_vehicle(tank=80.0)
        fuel = pd.DataFrame([make_txn("GP 01 TST", datetime(2024,1,1,8,0), 80.0, 10000)])
        result = fuel_engine._check_ghost_fillup(
            fuel.merge(veh[["tank_capacity_litres","fleet_category"]], left_on="vehicle_id", right_index=True)
        )
        assert not result["flag_ghost_fillup"].any()


# ---------------------------------------------------------------------------
# Rapid re-fill
# ---------------------------------------------------------------------------

class TestRapidRefill:
    def test_normal_gap_not_flagged(self):
        txns = pd.DataFrame([
            make_txn("GP 01 TST", datetime(2024,1,1,8,0),  50.0, 10000),
            make_txn("GP 01 TST", datetime(2024,1,3,10,0), 55.0, 10300),
        ])
        result = fuel_engine._check_rapid_refill(txns, min_gap_hours=4)
        assert not result.iloc[1]["flag_rapid_refill"]

    def test_rapid_gap_flagged(self):
        txns = pd.DataFrame([
            make_txn("GP 01 TST", datetime(2024,1,1,8,0), 50.0, 10000),
            make_txn("GP 01 TST", datetime(2024,1,1,9,30), 55.0, 10020),
        ])
        result = fuel_engine._check_rapid_refill(txns, min_gap_hours=4)
        assert result.iloc[1]["flag_rapid_refill"]

    def test_first_txn_never_flagged(self):
        txns = pd.DataFrame([
            make_txn("GP 01 TST", datetime(2024,1,1,8,0), 50.0, 10000),
        ])
        result = fuel_engine._check_rapid_refill(txns, min_gap_hours=4)
        assert not result.iloc[0]["flag_rapid_refill"]


# ---------------------------------------------------------------------------
# After-hours
# ---------------------------------------------------------------------------

class TestAfterHours:
    def test_daytime_not_flagged(self):
        txns = pd.DataFrame([make_txn("GP 01 TST", datetime(2024,1,1,10,0), 50.0, 10000)])
        result = fuel_engine._check_after_hours(txns, start_hour=5, end_hour=20)
        assert not result["flag_after_hours"].any()

    def test_midnight_flagged(self):
        txns = pd.DataFrame([make_txn("GP 01 TST", datetime(2024,1,1,1,0), 50.0, 10000)])
        result = fuel_engine._check_after_hours(txns, start_hour=5, end_hour=20)
        assert result["flag_after_hours"].any()

    def test_late_evening_flagged(self):
        txns = pd.DataFrame([make_txn("GP 01 TST", datetime(2024,1,1,22,0), 50.0, 10000)])
        result = fuel_engine._check_after_hours(txns, start_hour=5, end_hour=20)
        assert result["flag_after_hours"].any()


# ---------------------------------------------------------------------------
# Duplicate transactions
# ---------------------------------------------------------------------------

class TestDuplicateTransaction:
    def test_unique_txns_not_flagged(self):
        txns = pd.DataFrame([
            make_txn("GP 01 TST", datetime(2024,1,1,8,0),  50.0, 10000, txn_id="TXN-001"),
            make_txn("GP 01 TST", datetime(2024,1,3,10,0), 55.0, 10300, txn_id="TXN-002"),
        ])
        result = fuel_engine._check_duplicate_txn(txns)
        assert not result["flag_duplicate_txn"].any()

    def test_duplicate_txn_flagged(self):
        txns = pd.DataFrame([
            make_txn("GP 01 TST", datetime(2024,1,1,8,0),  50.0, 10000, txn_id="TXN-001"),
            make_txn("GP 01 TST", datetime(2024,1,3,10,0), 55.0, 10300, txn_id="TXN-001"),
        ])
        result = fuel_engine._check_duplicate_txn(txns)
        assert result["flag_duplicate_txn"].all()


# ---------------------------------------------------------------------------
# Haversine utility
# ---------------------------------------------------------------------------

class TestHaversine:
    def test_same_point_is_zero(self):
        d = fuel_engine._haversine(-26.2041, 28.0473, -26.2041, 28.0473)
        assert d == pytest.approx(0.0, abs=1e-6)

    def test_jhb_to_pta_approx_50km(self):
        d = fuel_engine._haversine(-26.2041, 28.0473, -25.7479, 28.2293)
        assert 45 < d < 65

    def test_symmetry(self):
        d1 = fuel_engine._haversine(-26.2, 28.0, -25.7, 28.2)
        d2 = fuel_engine._haversine(-25.7, 28.2, -26.2, 28.0)
        assert d1 == pytest.approx(d2, rel=1e-6)
