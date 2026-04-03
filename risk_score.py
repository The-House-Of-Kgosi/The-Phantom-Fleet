"""
src/risk_score.py
-----------------
Composite vehicle risk scoring engine.

Merges outputs from fuel_engine, route_engine, and auxiliary into a
single risk score per vehicle. Classifies vehicles into risk tiers
and produces a fleet-wide ranked leaderboard.

Risk score = weighted sum of module scores, normalised to 0–100.
"""

import pandas as pd
import numpy as np


DEFAULT_CONFIG = {
    "weights": {
        "fuel":      0.45,
        "route":     0.35,
        "auxiliary": 0.20,
    },
    "thresholds": {
        "low":      30,
        "medium":   55,
        "high":     75,
        "critical": 90,
    },
}


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def run(fuel_results: pd.DataFrame, route_results: pd.DataFrame,
        aux_results: pd.DataFrame, vehicles_df: pd.DataFrame,
        config: dict = None) -> pd.DataFrame:
    """
    Merge module outputs and compute composite risk scores.

    Parameters
    ----------
    fuel_results    : Output of fuel_engine.run()
    route_results   : Output of route_engine.run()
    aux_results     : Output of auxiliary.run()
    vehicles_df     : Master vehicle table (from ingest)
    config          : Optional config dict

    Returns
    -------
    DataFrame with one row per vehicle:
      vehicle_id, make, model, fleet_category, home_depot,
      fuel_risk_score, route_risk_score, auxiliary_risk_score,
      composite_risk_score, risk_tier, fleet_percentile
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    w = cfg["weights"]

    # --- Merge module scores ---
    merged = _safe_merge(fuel_results,  "vehicle_id", "fuel_risk_score")
    merged = _safe_merge_into(merged, route_results, "vehicle_id", "route_risk_score")
    merged = _safe_merge_into(merged, aux_results,   "vehicle_id", "auxiliary_risk_score")

    # Fill missing scores with 0
    for col in ["fuel_risk_score", "route_risk_score", "auxiliary_risk_score"]:
        if col not in merged.columns:
            merged[col] = 0.0
        merged[col] = merged[col].fillna(0.0)

    # --- Composite score ---
    merged["composite_risk_score"] = (
        merged["fuel_risk_score"]      * w["fuel"]
        + merged["route_risk_score"]   * w["route"]
        + merged["auxiliary_risk_score"] * w["auxiliary"]
    ).round(1).clip(0, 100)

    # --- Risk tier classification ---
    thresholds = cfg["thresholds"]
    merged["risk_tier"] = merged["composite_risk_score"].apply(
        lambda s: _classify(s, thresholds)
    )

    # --- Fleet percentile ---
    merged["fleet_percentile"] = merged["composite_risk_score"].rank(pct=True).mul(100).round(1)

    # --- Attach vehicle metadata ---
    meta_cols = ["make", "model", "fleet_category", "home_depot", "assigned_driver",
                 "tank_capacity_litres"]
    available_meta = [c for c in meta_cols if c in vehicles_df.columns]
    merged = merged.merge(
        vehicles_df[available_meta].reset_index(),
        on="vehicle_id", how="left"
    )

    # --- Sort by risk descending ---
    merged = merged.sort_values("composite_risk_score", ascending=False).reset_index(drop=True)
    merged.insert(0, "rank", range(1, len(merged) + 1))

    return merged


def evaluate(risk_df: pd.DataFrame, ground_truth: dict,
             threshold: float = 30.0) -> dict:
    """
    Evaluate detection performance against ground truth labels.

    Parameters
    ----------
    risk_df      : Output of risk_score.run()
    ground_truth : Dict mapping vehicle_id → set of fraud_types
    threshold    : composite_risk_score cutoff to classify as flagged

    Returns
    -------
    Dict with precision, recall, f1, and confusion counts
    """
    if not ground_truth:
        return {}

    all_vehicles = set(risk_df["vehicle_id"])
    true_fraud   = set(ground_truth.keys()) & all_vehicles
    flagged      = set(
        risk_df.loc[risk_df["composite_risk_score"] >= threshold, "vehicle_id"]
    )

    tp = len(flagged & true_fraud)
    fp = len(flagged - true_fraud)
    fn = len(true_fraud - flagged)
    tn = len(all_vehicles - flagged - true_fraud)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    return {
        "true_positives":  tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives":  tn,
        "precision":       round(precision, 3),
        "recall":          round(recall, 3),
        "f1":              round(f1, 3),
        "flagged_vehicles": len(flagged),
        "fraud_vehicles":   len(true_fraud),
        "threshold_used":   threshold,
    }


def fleet_summary(risk_df: pd.DataFrame) -> dict:
    """Return high-level fleet summary statistics."""
    tier_counts = risk_df["risk_tier"].value_counts().to_dict()
    return {
        "total_vehicles":       len(risk_df),
        "critical":             tier_counts.get("critical", 0),
        "high":                 tier_counts.get("high", 0),
        "medium":               tier_counts.get("medium", 0),
        "low":                  tier_counts.get("low", 0),
        "avg_composite_score":  round(risk_df["composite_risk_score"].mean(), 1),
        "max_composite_score":  round(risk_df["composite_risk_score"].max(), 1),
        "top_vehicle":          risk_df.iloc[0]["vehicle_id"] if len(risk_df) > 0 else None,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _classify(score: float, thresholds: dict) -> str:
    if score >= thresholds["critical"]:
        return "critical"
    if score >= thresholds["high"]:
        return "high"
    if score >= thresholds["medium"]:
        return "medium"
    return "low"


def _safe_merge(df: pd.DataFrame, id_col: str, score_col: str) -> pd.DataFrame:
    """Extract only id and score columns from a results dataframe."""
    if df is None or df.empty:
        return pd.DataFrame(columns=[id_col, score_col])
    cols = [id_col] + ([score_col] if score_col in df.columns else [])
    return df[cols].copy()


def _safe_merge_into(base: pd.DataFrame, new_df: pd.DataFrame,
                     id_col: str, score_col: str) -> pd.DataFrame:
    if new_df is None or new_df.empty:
        return base
    cols = [id_col] + ([score_col] if score_col in new_df.columns else [])
    return base.merge(new_df[cols], on=id_col, how="outer")
