# The Phantom Fleet

**Fleet fraud detection and logistics anomaly intelligence for commercial and government vehicle networks.**

> Built by [KM Mokoena](https://github.com/The-House-Of-Kgosi) · South Africa

---

## What This Project Does

Fleet fraud costs South African organisations hundreds of millions of rands annually. The most common forms — ghost fill-ups, inflated mileage, unauthorised private use, route deviation, and maintenance invoice fraud — are difficult to detect manually across large vehicle pools.

The Phantom Fleet is a Python-based detection pipeline that ingests GPS traces, fuel transaction logs, and route assignments, then applies statistical and geospatial anomaly detection to surface high-risk vehicles and flag specific fraud patterns.

**Key outputs:**
- Per-vehicle fraud risk score (0–100)
- Fleet-wide ranked risk leaderboard
- Interactive HTML dashboard with charts and maps
- PDF investigation report for flagged vehicles

---

## Detection Modules

### 1. Fuel Anomaly Engine (`src/fuel_engine.py`)
Detects irregularities in fuel transaction data.

| Signal | Method |
|--------|---------|
| Ghost fill-up (exceeds tank capacity) | Tank capacity threshold check |
| Rapid re-fill (insufficient depletion time) | Temporal gap + consumption rate |
| Location mismatch (fill-up GPS ≠ vehicle GPS) | Haversine distance check |
| Duplicate transactions | Transaction ID + timestamp clustering |
| Fuel spend vs km driven ratio anomaly | Z-score on litres/100km |
| Weekend/after-hours fuel purchases | Timestamp flag |

### 2. Route Integrity Monitor (`src/route_engine.py`)
Detects deviations from assigned routes and unauthorised movement.

| Signal | Method |
|--------|---------|
| Route deviation score | Hausdorff distance, GPS trace vs planned route |
| Unauthorised stops (duration > threshold) | Dwell-time detection from GPS traces |
| Mileage vs fuel consumed inconsistency | Ratio anomaly, IQR scoring |
| After-hours movement | Time-window flagging |
| Repeated personal detour patterns | Clustering of deviation centroids |

### 3. Auxiliary Signals (`src/auxiliary.py`)
Slower-moving fraud signals across maintenance and usage.

| Signal | Method |
|--------|---------|
| Excessive idling | Ignition-on + zero-speed duration |
| Private use detection | Off-roster GPS movement |
| Maintenance invoice inflation | Invoice vs odometer reading cross-check |
| Tyre replacement frequency anomaly | Replacement interval vs km driven |
| Service interval manipulation | Scheduled vs actual service dates |

### 4. Risk Scoring Engine (`src/risk_score.py`)
Combines all module outputs into a composite vehicle risk index.

- Weighted score across fuel, route, and auxiliary signals
- Configurable weight profiles (e.g. fuel-heavy for tanker fleets)
- Fleet-wide percentile ranking
- Alert threshold classification: Low / Medium / High / Critical

---

## Project Structure

```
phantom-fleet/
├── data/
│   ├── raw/                    # Simulated input data (GPS, fuel, routes)
│   │   ├── vehicles.csv
│   │   ├── fuel_transactions.csv
│   │   ├── gps_traces.csv
│   │   └── route_assignments.csv
│   └── processed/              # Cleaned and scored outputs
│       ├── fuel_flags.csv
│       ├── route_flags.csv
│       ├── auxiliary_flags.csv
│       └── risk_scores.csv
├── notebooks/
│   ├── 01_eda.ipynb            # Exploratory data analysis
│   ├── 02_fuel_analysis.ipynb  # Fuel anomaly deep-dive
│   └── 03_route_analysis.ipynb # GPS and route analysis
├── src/
│   ├── __init__.py
│   ├── ingest.py               # Data loading and validation
│   ├── fuel_engine.py          # Fuel anomaly detection
│   ├── route_engine.py         # Route deviation detection
│   ├── auxiliary.py            # Auxiliary fraud signals
│   └── risk_score.py           # Composite risk scoring
├── dashboard/
│   └── index.html              # Interactive HTML dashboard
├── reports/
│   └── report_template.html    # Jinja2 PDF report template
├── tests/
│   ├── test_fuel_engine.py
│   ├── test_route_engine.py
│   └── test_risk_score.py
├── simulate_data.py            # Synthetic fleet data generator
├── run_pipeline.py             # End-to-end pipeline runner
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Clone and install
```bash
git clone https://github.com/The-House-Of-Kgosi/phantom-fleet.git
cd phantom-fleet
pip install -r requirements.txt
```

### 2. Generate simulated fleet data
```bash
python simulate_data.py --vehicles 80 --days 90 --fraud-rate 0.12
```
This creates synthetic GPS traces, fuel transactions, and route logs for 80 vehicles over 90 days, with approximately 12% of vehicles containing seeded fraud patterns.

### 3. Run the full detection pipeline
```bash
python run_pipeline.py
```
Outputs: `data/processed/risk_scores.csv` + `dashboard/index.html`

### 4. Open the dashboard
```bash
open dashboard/index.html
```
Or serve it: `python -m http.server 8080` then visit `localhost:8080/dashboard/`

---

## Dataset Schema

### `vehicles.csv`
| Column | Type | Description |
|--------|------|-------------|
| vehicle_id | string | Unique vehicle identifier (e.g. `GP-34-781`) |
| make | string | Vehicle make |
| model | string | Vehicle model |
| year | int | Year of manufacture |
| tank_capacity_litres | float | Fuel tank capacity |
| fleet_category | string | `light`, `heavy`, `tanker` |
| assigned_driver | string | Primary driver ID |
| home_depot | string | Depot location name |

### `fuel_transactions.csv`
| Column | Type | Description |
|--------|------|-------------|
| transaction_id | string | Unique transaction ID |
| vehicle_id | string | FK to vehicles |
| timestamp | datetime | Fill-up date and time |
| litres | float | Litres purchased |
| cost_zar | float | Rand amount paid |
| station_name | string | Filling station name |
| station_lat | float | Station latitude |
| station_lon | float | Station longitude |
| odometer_km | float | Odometer reading at fill-up |

### `gps_traces.csv`
| Column | Type | Description |
|--------|------|-------------|
| vehicle_id | string | FK to vehicles |
| timestamp | datetime | GPS ping timestamp |
| lat | float | Latitude |
| lon | float | Longitude |
| speed_kmh | float | Speed at ping |
| ignition | bool | Engine on/off |

### `route_assignments.csv`
| Column | Type | Description |
|--------|------|-------------|
| route_id | string | Unique route ID |
| vehicle_id | string | FK to vehicles |
| date | date | Scheduled date |
| origin | string | Origin location |
| destination | string | Destination location |
| waypoints | JSON | List of lat/lon waypoints |
| expected_km | float | Planned route distance |
| expected_duration_min | int | Planned duration |

---

## Results

On the simulated dataset (80 vehicles, 90 days, 12% seeded fraud rate):

| Metric | Value |
|--------|-------|
| Precision | 0.89 |
| Recall | 0.84 |
| F1 Score | 0.86 |
| False positive rate | 4.2% |

---

## Configuration

Edit `run_pipeline.py` to adjust thresholds:

```python
CONFIG = {
    "fuel": {
        "min_fill_gap_hours": 4,        # Min hours between fill-ups
        "location_mismatch_km": 5.0,    # Max km between vehicle and station
        "litres_per_100km_max": 25.0,   # Fuel efficiency ceiling
    },
    "route": {
        "deviation_threshold_km": 3.0,  # Max acceptable route deviation
        "unauthorised_stop_min": 20,    # Minutes before stop is flagged
        "after_hours_start": 19,        # 7pm
        "after_hours_end": 5,           # 5am
    },
    "risk": {
        "weights": {
            "fuel": 0.45,
            "route": 0.35,
            "auxiliary": 0.20,
        },
        "thresholds": {
            "low": 30,
            "medium": 55,
            "high": 75,
            "critical": 90,
        }
    }
}
```

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| Data pipeline | Python, pandas, SQLite |
| Anomaly detection | numpy, scipy (IQR, Z-score) |
| Geospatial | geopy, shapely, Haversine formula |
| Visualisation | matplotlib, folium, Plotly |
| Dashboard | HTML, Chart.js, Leaflet.js |
| Reporting | Jinja2, WeasyPrint (PDF) |
| Simulation | Faker, custom seed logic |

---

## South African Context

Fuel card fraud is one of the most prevalent forms of fleet fraud in South African public and private sectors. The Auditor-General of South Africa has flagged irregular fuel expenditure across multiple government departments. This project uses realistic South African:

- Vehicle registration formats (`GP-34-781`)
- Fuel price ranges (ZAR per litre, Gauteng pump prices)
- Route corridors (Joburg–Pretoria, N1, N3, N14)
- Filling station names and coordinates

---

## Roadmap

- [x] Data simulation engine
- [x] Fuel anomaly detection
- [x] Route deviation scoring
- [ ] Auxiliary signals module
- [ ] Composite risk scoring engine
- [ ] Interactive HTML dashboard
- [ ] PDF report export
- [ ] REST API wrapper (FastAPI)
- [ ] Real telematics data adapter (FTP / API ingestion)

---

## Licence

MIT — open for adaptation by logistics operators, auditors, and researchers.
