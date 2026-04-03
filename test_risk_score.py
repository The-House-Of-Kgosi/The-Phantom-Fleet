"""
tests/test_risk_score.py
------------------------
Unit tests for the composite risk scoring engine.
"""

import sys
import os
import pytest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import risk_score


def make_scores(fuel, route, aux):
    """Helper to build minimal results dataframes."""
    return (
        pd.DataFrame([{"vehicle_id": "GP 01 TST", "fuel_risk_score": fuel}]),
        pd.DataFrame([{"vehicle_id": "GP 01 TST", "route_risk_score": route}]),
        pd.DataFrame([{"vehicle_id": "GP 01 TST", "auxiliary_risk_score": aux}]),
    )


def make_vehicles():
    return pd.DataFrame([{
        "vehicle_id":           "GP 01 TST",
        "make":                 "Toyota",
        "model":                "Hilux",
        "fleet_category":       "light",
        "home_depot":           "Sandton",
        "assigned_driver":      "DRV-0001",
        "tank_capacity_litres": 80.0,
    }]).set_index("vehicle_id")


class TestCompositeScore:
    def test_zero_scores_give_zero_composite(self):
        f, r, a = make_scores(0, 0, 0)
        result = risk_score.run(f, r, a, make_vehicles())
        assert result.iloc[0]["composite_risk_score"] == pytest.approx(0.0, abs=0.1)

    def test_max_scores_give_hundred(self):
        f, r, a = make_scores(100, 100, 100)
        result = risk_score.run(f, r, a, make_vehicles())
        assert result.iloc[0]["composite_risk_score"] == pytest.approx(100.0, abs=0.1)

    def test_weights_sum_to_one(self):
        cfg = risk_score.DEFAULT_CONFIG
        w = cfg["weights"]
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-6)

    def test_fuel_dominant_weighting(self):
        # Fuel = 100, Route = 0, Aux = 0 → composite ≈ 45 (fuel weight)
        f, r, a = make_scores(100, 0, 0)
        result = risk_score.run(f, r, a, make_vehicles())
        composite = result.iloc[0]["composite_risk_score"]
        assert 40 < composite < 50


class TestRiskTierClassification:
    def test_low_tier(self):
        assert risk_score._classify(20, risk_score.DEFAULT_CONFIG["thresholds"]) == "low"

    def test_medium_tier(self):
        assert risk_score._classify(60, risk_score.DEFAULT_CONFIG["thresholds"]) == "medium"

    def test_high_tier(self):
        assert risk_score._classify(80, risk_score.DEFAULT_CONFIG["thresholds"]) == "high"

    def test_critical_tier(self):
        assert risk_score._classify(95, risk_score.DEFAULT_CONFIG["thresholds"]) == "critical"

    def test_boundary_medium(self):
        # Score exactly at medium threshold → medium, not low
        assert risk_score._classify(55, risk_score.DEFAULT_CONFIG["thresholds"]) == "medium"


class TestEvaluation:
    def test_perfect_detection(self):
        scores = pd.DataFrame([
            {"vehicle_id": "GP 01 TST", "composite_risk_score": 90},
            {"vehicle_id": "GP 02 TST", "composite_risk_score": 10},
        ])
        ground_truth = {"GP 01 TST": {"ghost_fillup"}}
        metrics = risk_score.evaluate(scores, ground_truth, threshold=50)
        assert metrics["precision"] == 1.0
        assert metrics["recall"] == 1.0
        assert metrics["f1"] == 1.0

    def test_no_ground_truth_returns_empty(self):
        scores = pd.DataFrame([{"vehicle_id": "GP 01 TST", "composite_risk_score": 80}])
        metrics = risk_score.evaluate(scores, {})
        assert metrics == {}

    def test_false_positive_reduces_precision(self):
        scores = pd.DataFrame([
            {"vehicle_id": "GP 01 TST", "composite_risk_score": 90},
            {"vehicle_id": "GP 02 TST", "composite_risk_score": 80},
        ])
        ground_truth = {"GP 01 TST": {"ghost_fillup"}}
        metrics = risk_score.evaluate(scores, ground_truth, threshold=50)
        assert metrics["precision"] < 1.0
        assert metrics["false_positives"] == 1
