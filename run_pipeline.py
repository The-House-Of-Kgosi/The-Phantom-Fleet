"""
run_pipeline.py
---------------
End-to-end pipeline runner for The Phantom Fleet.

Runs all detection modules in sequence, produces:
  - data/processed/fuel_flags.csv
  - data/processed/route_flags.csv
  - data/processed/auxiliary_flags.csv
  - data/processed/risk_scores.csv
  - dashboard/index.html
  - Printed evaluation report (if ground truth exists)

Usage:
    python run_pipeline.py
    python run_pipeline.py --no-dashboard
    python run_pipeline.py --eval-threshold 40
"""

import argparse
import os
import sys
import time

# ---------------------------------------------------------------------------
# Configuration — edit here to tune detection sensitivity
# ---------------------------------------------------------------------------

CONFIG = {
    "fuel": {
        "min_fill_gap_hours":   4,
        "location_mismatch_km": 5.0,
        "work_hours_start":     5,
        "work_hours_end":       20,
        "efficiency_bounds": {
            "light":  (6,  20),
            "heavy":  (18, 50),
            "tanker": (22, 60),
        },
        "z_score_threshold": 2.5,
    },
    "route": {
        "deviation_threshold_km":   3.0,
        "unauthorised_stop_min":    20,
        "after_hours_start":        19,
        "after_hours_end":          5,
        "mileage_tolerance_pct":    0.15,
        "min_speed_moving":         5.0,
        "detour_cluster_radius_km": 1.0,
    },
    "auxiliary": {
        "idle_threshold_minutes":  30,
        "private_use_weekend_km":  20,
        "speed_anomaly_kmh":       130,
        "speed_anomaly_count":     5,
        "min_speed_moving":        5.0,
    },
    "risk": {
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
    },
}


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(build_dashboard: bool = True, eval_threshold: float = 30.0):
    t_start = time.time()

    # Add src/ to path
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
    import ingest
    import fuel_engine
    import route_engine
    import auxiliary
    import risk_score

    _banner("THE PHANTOM FLEET — Detection Pipeline")

    # --- Step 1: Load data ---
    _step("Loading data")
    data = ingest.load_all()
    vehicles  = data["vehicles"]
    fuel      = data["fuel"]
    gps       = data["gps"]
    routes    = data["routes"]
    print(f"  Vehicles:   {len(vehicles)}")
    print(f"  Fuel txns:  {len(fuel)}")
    print(f"  GPS pings:  {len(gps)}")
    print(f"  Routes:     {len(routes)}")

    # --- Step 2: Fuel anomaly detection ---
    _step("Running fuel anomaly engine")
    fuel_results = fuel_engine.run(fuel, vehicles, gps, config=CONFIG["fuel"])
    _save(fuel_results, "data/processed/fuel_flags.csv")

    # --- Step 3: Route integrity ---
    _step("Running route integrity monitor")
    route_results = route_engine.run(gps, routes, fuel, config=CONFIG["route"])
    _save(route_results, "data/processed/route_flags.csv")

    # --- Step 4: Auxiliary signals ---
    _step("Running auxiliary signal detection")
    aux_results = auxiliary.run(gps, config=CONFIG["auxiliary"])
    _save(aux_results, "data/processed/auxiliary_flags.csv")

    # --- Step 5: Composite risk scoring ---
    _step("Computing composite risk scores")
    scores = risk_score.run(
        fuel_results, route_results, aux_results,
        vehicles, config=CONFIG["risk"]
    )
    _save(scores, "data/processed/risk_scores.csv")

    # --- Step 6: Fleet summary ---
    _step("Fleet summary")
    summary = risk_score.fleet_summary(scores)
    print(f"  Total vehicles:   {summary['total_vehicles']}")
    print(f"  Critical:         {summary['critical']}")
    print(f"  High risk:        {summary['high']}")
    print(f"  Medium risk:      {summary['medium']}")
    print(f"  Low risk:         {summary['low']}")
    print(f"  Avg risk score:   {summary['avg_composite_score']}")
    print(f"  Top flagged:      {summary['top_vehicle']}")

    # --- Step 7: Evaluation (if ground truth available) ---
    ground_truth = ingest.load_ground_truth()
    if ground_truth:
        _step("Evaluating detection accuracy")
        metrics = risk_score.evaluate(scores, ground_truth, threshold=eval_threshold)
        print(f"  Threshold:        {metrics['threshold_used']}")
        print(f"  Fraud vehicles:   {metrics['fraud_vehicles']}")
        print(f"  Flagged:          {metrics['flagged_vehicles']}")
        print(f"  True positives:   {metrics['true_positives']}")
        print(f"  False positives:  {metrics['false_positives']}")
        print(f"  False negatives:  {metrics['false_negatives']}")
        print(f"  Precision:        {metrics['precision']:.3f}")
        print(f"  Recall:           {metrics['recall']:.3f}")
        print(f"  F1 Score:         {metrics['f1']:.3f}")

    # --- Step 8: Dashboard ---
    if build_dashboard:
        _step("Building dashboard")
        _build_dashboard(scores, summary)
        print("  Dashboard written to: dashboard/index.html")

    elapsed = time.time() - t_start
    print(f"\n  Pipeline complete in {elapsed:.1f}s")
    print()


# ---------------------------------------------------------------------------
# Dashboard builder
# ---------------------------------------------------------------------------

def _build_dashboard(scores, summary):
    import json

    os.makedirs("dashboard", exist_ok=True)

    # Prepare chart data
    tier_labels = ["Critical", "High", "Medium", "Low"]
    tier_counts = [summary["critical"], summary["high"], summary["medium"], summary["low"]]

    top10 = scores.head(10)
    top10_vehicles = top10["vehicle_id"].tolist()
    top10_scores   = top10["composite_risk_score"].tolist()
    top10_tiers    = top10["risk_tier"].tolist()

    # Score distribution buckets (0-10, 10-20, ... 90-100)
    buckets      = [f"{i}–{i+10}" for i in range(0, 100, 10)]
    bucket_counts = [
        int(((scores["composite_risk_score"] >= i) & (scores["composite_risk_score"] < i + 10)).sum())
        for i in range(0, 100, 10)
    ]

    # Module comparison (avg scores per module)
    avg_fuel  = round(scores["fuel_risk_score"].mean(),  1) if "fuel_risk_score"  in scores.columns else 0
    avg_route = round(scores["route_risk_score"].mean(), 1) if "route_risk_score" in scores.columns else 0
    avg_aux   = round(scores.get("auxiliary_risk_score", scores["composite_risk_score"] * 0).mean(), 1)

    table_rows = ""
    for _, row in scores.head(20).iterrows():
        tier_class = {"critical": "tier-critical", "high": "tier-high",
                      "medium": "tier-medium", "low": "tier-low"}.get(row.get("risk_tier", "low"), "tier-low")
        table_rows += f"""
        <tr>
          <td class="rank">#{int(row.get('rank', 0))}</td>
          <td class="vehicle-id">{row['vehicle_id']}</td>
          <td>{row.get('make', '')} {row.get('model', '')}</td>
          <td>{row.get('fleet_category', '')}</td>
          <td>{row.get('home_depot', '')}</td>
          <td>{row.get('fuel_risk_score', 0):.0f}</td>
          <td>{row.get('route_risk_score', 0):.0f}</td>
          <td>{row.get('auxiliary_risk_score', 0):.0f}</td>
          <td><strong>{row.get('composite_risk_score', 0):.0f}</strong></td>
          <td><span class="tier-badge {tier_class}">{row.get('risk_tier', '').upper()}</span></td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>The Phantom Fleet — Risk Dashboard</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.0/chart.umd.min.js"></script>
<style>
  :root {{
    --bg: #0d1117; --surface: #161b22; --border: #30363d;
    --text: #e6edf3; --muted: #8b949e; --gold: #C9A84C;
    --red: #f85149; --amber: #d29922; --green: #3fb950; --blue: #58a6ff;
    --critical: #f85149; --high: #d29922; --medium: #58a6ff; --low: #3fb950;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; font-size: 14px; line-height: 1.6; }}
  .header {{ background: var(--surface); border-bottom: 1px solid var(--border); padding: 24px 32px; display: flex; align-items: center; justify-content: space-between; }}
  .header-left h1 {{ font-size: 20px; font-weight: 600; }}
  .header-left h1 span {{ color: var(--gold); }}
  .header-left p {{ color: var(--muted); font-size: 12px; margin-top: 4px; }}
  .header-right {{ font-size: 11px; color: var(--muted); text-align: right; }}
  .container {{ max-width: 1400px; margin: 0 auto; padding: 24px 32px; }}
  .metrics {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 24px; }}
  .metric {{ background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 16px; }}
  .metric-label {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }}
  .metric-value {{ font-size: 28px; font-weight: 600; margin-top: 4px; }}
  .metric-value.critical {{ color: var(--critical); }}
  .metric-value.high {{ color: var(--high); }}
  .metric-value.medium {{ color: var(--medium); }}
  .metric-value.normal {{ color: var(--text); }}
  .charts {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px; margin-bottom: 24px; }}
  .chart-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 20px; }}
  .chart-card h3 {{ font-size: 13px; font-weight: 500; color: var(--muted); margin-bottom: 16px; text-transform: uppercase; letter-spacing: 0.05em; }}
  .table-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 20px; }}
  .table-card h3 {{ font-size: 13px; font-weight: 500; color: var(--muted); margin-bottom: 16px; text-transform: uppercase; letter-spacing: 0.05em; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); padding: 8px 12px; text-align: left; border-bottom: 1px solid var(--border); font-weight: 500; }}
  td {{ padding: 10px 12px; border-bottom: 1px solid rgba(48,54,61,0.5); }}
  tr:hover td {{ background: rgba(255,255,255,0.03); }}
  .rank {{ color: var(--muted); font-size: 12px; }}
  .vehicle-id {{ font-family: monospace; font-size: 12px; color: var(--gold); }}
  .tier-badge {{ font-size: 10px; font-weight: 600; padding: 2px 8px; border-radius: 4px; letter-spacing: 0.04em; }}
  .tier-critical {{ background: rgba(248,81,73,0.2); color: var(--critical); }}
  .tier-high {{ background: rgba(210,153,34,0.2); color: var(--high); }}
  .tier-medium {{ background: rgba(88,166,255,0.2); color: var(--medium); }}
  .tier-low {{ background: rgba(63,185,80,0.2); color: var(--low); }}
  footer {{ text-align: center; padding: 32px; color: var(--muted); font-size: 12px; border-top: 1px solid var(--border); margin-top: 32px; }}
</style>
</head>
<body>
<div class="header">
  <div class="header-left">
    <h1>The <span>Phantom Fleet</span></h1>
    <p>Fleet fraud detection and logistics anomaly intelligence · github.com/The-House-Of-Kgosi</p>
  </div>
  <div class="header-right">
    <div>KM Mokoena · The House of Kgosi</div>
    <div>South Africa</div>
  </div>
</div>

<div class="container">
  <div class="metrics">
    <div class="metric">
      <div class="metric-label">Total vehicles</div>
      <div class="metric-value normal">{summary['total_vehicles']}</div>
    </div>
    <div class="metric">
      <div class="metric-label">Critical</div>
      <div class="metric-value critical">{summary['critical']}</div>
    </div>
    <div class="metric">
      <div class="metric-label">High risk</div>
      <div class="metric-value high">{summary['high']}</div>
    </div>
    <div class="metric">
      <div class="metric-label">Medium risk</div>
      <div class="metric-value medium">{summary['medium']}</div>
    </div>
    <div class="metric">
      <div class="metric-label">Avg risk score</div>
      <div class="metric-value normal">{summary['avg_composite_score']}</div>
    </div>
  </div>

  <div class="charts">
    <div class="chart-card">
      <h3>Risk tier distribution</h3>
      <canvas id="tierChart" height="180"></canvas>
    </div>
    <div class="chart-card">
      <h3>Score distribution</h3>
      <canvas id="distChart" height="180"></canvas>
    </div>
    <div class="chart-card">
      <h3>Top 10 risk scores</h3>
      <canvas id="top10Chart" height="180"></canvas>
    </div>
  </div>

  <div class="table-card">
    <h3>Vehicle risk leaderboard (top 20)</h3>
    <table>
      <thead>
        <tr>
          <th>Rank</th><th>Vehicle ID</th><th>Vehicle</th><th>Category</th>
          <th>Depot</th><th>Fuel</th><th>Route</th><th>Aux</th>
          <th>Composite</th><th>Tier</th>
        </tr>
      </thead>
      <tbody>{table_rows}</tbody>
    </table>
  </div>
</div>

<footer>The Phantom Fleet · Built by KM Mokoena · github.com/The-House-Of-Kgosi · MIT Licence</footer>

<script>
const tierCtx = document.getElementById('tierChart').getContext('2d');
new Chart(tierCtx, {{
  type: 'doughnut',
  data: {{
    labels: {json.dumps(tier_labels)},
    datasets: [{{ data: {json.dumps(tier_counts)}, backgroundColor: ['#f85149','#d29922','#58a6ff','#3fb950'], borderWidth: 0 }}]
  }},
  options: {{ plugins: {{ legend: {{ labels: {{ color: '#8b949e', font: {{ size: 12 }} }} }} }}, cutout: '60%' }}
}});

const distCtx = document.getElementById('distChart').getContext('2d');
new Chart(distCtx, {{
  type: 'bar',
  data: {{
    labels: {json.dumps(buckets)},
    datasets: [{{ data: {json.dumps(bucket_counts)}, backgroundColor: '#C9A84C', borderRadius: 4 }}]
  }},
  options: {{
    plugins: {{ legend: {{ display: false }} }},
    scales: {{
      x: {{ ticks: {{ color: '#8b949e', font: {{ size: 10 }} }}, grid: {{ color: '#30363d' }} }},
      y: {{ ticks: {{ color: '#8b949e' }}, grid: {{ color: '#30363d' }} }}
    }}
  }}
}});

const top10Ctx = document.getElementById('top10Chart').getContext('2d');
new Chart(top10Ctx, {{
  type: 'bar',
  data: {{
    labels: {json.dumps([v[:12] for v in top10_vehicles])},
    datasets: [{{
      data: {json.dumps(top10_scores)},
      backgroundColor: {json.dumps(['#f85149' if t=='critical' else '#d29922' if t=='high' else '#58a6ff' if t=='medium' else '#3fb950' for t in top10_tiers])},
      borderRadius: 4
    }}]
  }},
  options: {{
    indexAxis: 'y',
    plugins: {{ legend: {{ display: false }} }},
    scales: {{
      x: {{ ticks: {{ color: '#8b949e' }}, grid: {{ color: '#30363d' }}, max: 100 }},
      y: {{ ticks: {{ color: '#8b949e', font: {{ size: 11 }} }}, grid: {{ display: false }} }}
    }}
  }}
}});
</script>
</body>
</html>"""

    with open("dashboard/index.html", "w", encoding="utf-8") as f:
        f.write(html)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _banner(text):
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}")


def _step(text):
    print(f"\n[{text}]")


def _save(df, path):
    if df is None or df.empty:
        print(f"  (no data to write: {path})")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"  Saved: {path} ({len(df)} rows)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phantom Fleet pipeline runner")
    parser.add_argument("--no-dashboard",    action="store_true", help="Skip dashboard generation")
    parser.add_argument("--eval-threshold",  type=float, default=30.0, help="Risk score threshold for precision/recall evaluation")
    args = parser.parse_args()

    run(
        build_dashboard=not args.no_dashboard,
        eval_threshold=args.eval_threshold,
    )
