"""
simulate_data.py
----------------
Synthetic fleet data generator for The Phantom Fleet.

Generates realistic South African fleet data with seeded fraud patterns.

Usage:
    python simulate_data.py --vehicles 80 --days 90 --fraud-rate 0.12

Outputs to data/raw/:
    vehicles.csv
    fuel_transactions.csv
    gps_traces.csv
    route_assignments.csv
"""

import argparse
import csv
import json
import math
import os
import random
from datetime import datetime, timedelta

from faker import Faker

fake = Faker("en_ZA")
random.seed(42)

# ---------------------------------------------------------------------------
# South African reference data
# ---------------------------------------------------------------------------

SA_PROVINCES = ["GP", "WC", "KZN", "LP", "MP", "NW", "FS", "EC", "NC"]

DEPOT_LOCATIONS = {
    "Johannesburg CBD":     (-26.2041, 28.0473),
    "Pretoria CBD":         (-25.7479, 28.2293),
    "Sandton":              (-26.1073, 28.0567),
    "Germiston":            (-26.2428, 28.1526),
    "Midrand":              (-25.9989, 28.1246),
    "Centurion":            (-25.8600, 28.1889),
    "Randburg":             (-26.0933, 27.9936),
    "Roodepoort":           (-26.1625, 27.8724),
    "Soweto":               (-26.2677, 27.8585),
    "Alberton":             (-26.2695, 28.1228),
}

FILLING_STATIONS = [
    {"name": "Engen Marlboro",       "lat": -26.0921, "lon": 28.0841},
    {"name": "BP Sandton",           "lat": -26.1073, "lon": 28.0523},
    {"name": "Shell Midrand",        "lat": -25.9989, "lon": 28.1289},
    {"name": "Caltex Germiston",     "lat": -26.2428, "lon": 28.1445},
    {"name": "Engen Centurion",      "lat": -25.8542, "lon": 28.1889},
    {"name": "BP Pretoria North",    "lat": -25.7236, "lon": 28.1874},
    {"name": "Total Roodepoort",     "lat": -26.1625, "lon": 27.8689},
    {"name": "Shell Alberton",       "lat": -26.2695, "lon": 28.1189},
    {"name": "Engen Randburg",       "lat": -26.0933, "lon": 27.9878},
    {"name": "BP Johannesburg CBD",  "lat": -26.2041, "lon": 28.0421},
    {"name": "Caltex Soweto",        "lat": -26.2677, "lon": 27.8541},
    {"name": "Total Benoni",         "lat": -26.1871, "lon": 28.3189},
    {"name": "Engen Springs",        "lat": -26.2478, "lon": 28.4512},
    {"name": "BP Vosloorus",         "lat": -26.3512, "lon": 28.2145},
    {"name": "Shell Kempton Park",   "lat": -26.1145, "lon": 28.2289},
]

VEHICLE_MAKES_MODELS = {
    "light": [
        ("Toyota", "Hilux"),
        ("Ford", "Ranger"),
        ("Nissan", "NP300"),
        ("Isuzu", "D-Max"),
        ("Mitsubishi", "Triton"),
    ],
    "heavy": [
        ("MAN", "TGS 26.440"),
        ("Volvo", "FM 440"),
        ("Mercedes-Benz", "Actros"),
        ("DAF", "XF 105"),
        ("Scania", "R 450"),
    ],
    "tanker": [
        ("MAN", "TGS 35.440"),
        ("Volvo", "FH 540"),
        ("Mercedes-Benz", "Actros 3344"),
    ],
}

TANK_CAPACITY = {
    "light":  {"min": 55,  "max": 80},
    "heavy":  {"min": 400, "max": 600},
    "tanker": {"min": 600, "max": 900},
}

FUEL_EFFICIENCY = {           # Litres per 100km (realistic range)
    "light":  {"min": 8,  "max": 14},
    "heavy":  {"min": 25, "max": 38},
    "tanker": {"min": 30, "max": 45},
}

FUEL_PRICE_ZAR = 22.50        # Rand per litre (Gauteng approximation)

ROUTE_CORRIDORS = [
    {
        "name":   "JHB–PTA N1",
        "origin": (-26.2041, 28.0473),
        "dest":   (-25.7479, 28.2293),
        "km":     58,
    },
    {
        "name":   "Sandton–Germiston",
        "origin": (-26.1073, 28.0567),
        "dest":   (-26.2428, 28.1526),
        "km":     22,
    },
    {
        "name":   "Midrand–Centurion",
        "origin": (-25.9989, 28.1246),
        "dest":   (-25.8600, 28.1889),
        "km":     18,
    },
    {
        "name":   "JHB–Soweto",
        "origin": (-26.2041, 28.0473),
        "dest":   (-26.2677, 27.8585),
        "km":     25,
    },
    {
        "name":   "Pretoria–Centurion",
        "origin": (-25.7479, 28.2293),
        "dest":   (-25.8600, 28.1889),
        "km":     15,
    },
    {
        "name":   "Roodepoort–Randburg",
        "origin": (-26.1625, 27.8724),
        "dest":   (-26.0933, 27.9936),
        "km":     12,
    },
]

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def registration_plate():
    province = random.choice(SA_PROVINCES)
    num = random.randint(1, 99)
    letters = "".join(random.choices("ABCDEFGHJKLMNPRSTUVWXYZ", k=3))
    return f"{province} {num:02d} {letters}"


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1))
         * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def interpolate_points(lat1, lon1, lat2, lon2, n_points):
    """Return n_points evenly spaced between two coordinates."""
    return [
        (
            lat1 + (lat2 - lat1) * i / (n_points - 1),
            lon1 + (lon2 - lon1) * i / (n_points - 1),
        )
        for i in range(n_points)
    ]


def jitter(val, pct=0.002):
    """Add tiny random noise to a coordinate."""
    return val + random.uniform(-pct, pct)


def nearest_station(lat, lon):
    return min(
        FILLING_STATIONS,
        key=lambda s: haversine_km(lat, lon, s["lat"], s["lon"]),
    )


# ---------------------------------------------------------------------------
# Vehicle generator
# ---------------------------------------------------------------------------

def generate_vehicles(n):
    vehicles = []
    depot_names = list(DEPOT_LOCATIONS.keys())
    driver_ids = [f"DRV-{i:04d}" for i in range(1, n + 1)]

    for i in range(n):
        fleet_cat = random.choices(
            ["light", "heavy", "tanker"], weights=[60, 30, 10]
        )[0]
        make, model = random.choice(VEHICLE_MAKES_MODELS[fleet_cat])
        tank = round(
            random.uniform(
                TANK_CAPACITY[fleet_cat]["min"],
                TANK_CAPACITY[fleet_cat]["max"],
            ),
            1,
        )
        depot = random.choice(depot_names)
        vehicles.append({
            "vehicle_id":          registration_plate(),
            "make":                make,
            "model":               model,
            "year":                random.randint(2016, 2023),
            "tank_capacity_litres": tank,
            "fleet_category":      fleet_cat,
            "assigned_driver":     driver_ids[i],
            "home_depot":          depot,
        })
    return vehicles


# ---------------------------------------------------------------------------
# Fraud label assignment
# ---------------------------------------------------------------------------

FRAUD_TYPES = [
    "ghost_fillup",
    "location_mismatch",
    "rapid_refill",
    "route_deviation",
    "after_hours",
    "excessive_idling",
    "duplicate_transaction",
]


def assign_fraud_labels(vehicles, fraud_rate):
    """Tag a proportion of vehicles with one or more fraud types."""
    fraud_map = {}
    n_fraud = int(len(vehicles) * fraud_rate)
    fraud_vehicles = random.sample([v["vehicle_id"] for v in vehicles], n_fraud)
    for vid in fraud_vehicles:
        n_types = random.randint(1, 3)
        fraud_map[vid] = random.sample(FRAUD_TYPES, n_types)
    return fraud_map


# ---------------------------------------------------------------------------
# Fuel transaction generator
# ---------------------------------------------------------------------------

def generate_fuel_transactions(vehicles, fraud_map, start_date, n_days):
    transactions = []
    txn_ids = set()

    for vehicle in vehicles:
        vid = vehicle["vehicle_id"]
        category = vehicle["fleet_category"]
        tank_cap = vehicle["tank_capacity_litres"]
        depot_name = vehicle["home_depot"]
        depot_lat, depot_lon = DEPOT_LOCATIONS[depot_name]
        fraud_types = fraud_map.get(vid, [])

        efficiency_min = FUEL_EFFICIENCY[category]["min"]
        efficiency_max = FUEL_EFFICIENCY[category]["max"]

        odometer = random.uniform(15000, 250000)
        current_date = start_date
        fuel_level = tank_cap * random.uniform(0.4, 0.8)

        while current_date < start_date + timedelta(days=n_days):
            # Decide whether to fill up today
            if fuel_level > tank_cap * 0.3 and random.random() > 0.3:
                km_today = random.uniform(80, 400)
                litres_per_100 = random.uniform(efficiency_min, efficiency_max)
                fuel_used = km_today * litres_per_100 / 100
                fuel_level = max(0, fuel_level - fuel_used)
                odometer += km_today
                current_date += timedelta(days=1)
                continue

            # Generate fill-up
            litres_to_fill = tank_cap - fuel_level
            station = nearest_station(depot_lat, depot_lon)
            station_lat = station["lat"]
            station_lon = station["lon"]

            hour = random.randint(6, 18)
            minute = random.randint(0, 59)
            ts = current_date.replace(hour=hour, minute=minute)

            # --- Inject fraud patterns ---

            if "ghost_fillup" in fraud_types and random.random() < 0.3:
                # Claim more fuel than tank can hold
                litres_to_fill = tank_cap * random.uniform(1.05, 1.35)

            if "location_mismatch" in fraud_types and random.random() < 0.4:
                # Fill-up station far from vehicle location
                far_station = random.choice(FILLING_STATIONS)
                while haversine_km(
                    depot_lat, depot_lon,
                    far_station["lat"], far_station["lon"]
                ) < 20:
                    far_station = random.choice(FILLING_STATIONS)
                station_lat = far_station["lat"]
                station_lon = far_station["lon"]
                station = far_station

            if "rapid_refill" in fraud_types and random.random() < 0.3:
                # Fill up again only 1–2 hours after last one
                ts = ts - timedelta(hours=random.uniform(1, 2))

            if "after_hours" in fraud_types and random.random() < 0.35:
                hour = random.choice([21, 22, 23, 0, 1, 2, 3])
                ts = ts.replace(hour=hour)

            # Duplicate transaction injection
            txn_id = f"TXN-{random.randint(100000, 999999)}"
            if "duplicate_transaction" in fraud_types and random.random() < 0.2:
                if txn_ids:
                    txn_id = random.choice(list(txn_ids))

            txn_ids.add(txn_id)

            litres_to_fill = round(max(1.0, litres_to_fill), 2)
            cost = round(litres_to_fill * FUEL_PRICE_ZAR, 2)
            odometer += random.uniform(5, 30)

            transactions.append({
                "transaction_id": txn_id,
                "vehicle_id":     vid,
                "timestamp":      ts.strftime("%Y-%m-%d %H:%M:%S"),
                "litres":         litres_to_fill,
                "cost_zar":       cost,
                "station_name":   station["name"],
                "station_lat":    station_lat,
                "station_lon":    station_lon,
                "odometer_km":    round(odometer, 1),
            })

            fuel_level = tank_cap * random.uniform(0.85, 1.0)
            km_advance = random.uniform(60, 300)
            litres_per_100 = random.uniform(efficiency_min, efficiency_max)
            fuel_used = km_advance * litres_per_100 / 100
            fuel_level = max(0, fuel_level - fuel_used)
            odometer += km_advance

            gap_days = random.randint(2, 7)
            current_date += timedelta(days=gap_days)

    return transactions


# ---------------------------------------------------------------------------
# GPS trace generator
# ---------------------------------------------------------------------------

def generate_gps_traces(vehicles, fraud_map, start_date, n_days):
    traces = []

    for vehicle in vehicles:
        vid = vehicle["vehicle_id"]
        depot_name = vehicle["home_depot"]
        depot_lat, depot_lon = DEPOT_LOCATIONS[depot_name]
        fraud_types = fraud_map.get(vid, [])

        current_date = start_date
        while current_date < start_date + timedelta(days=n_days):
            # Skip weekends occasionally (not for after-hours fraud vehicles)
            if current_date.weekday() >= 5 and "after_hours" not in fraud_types:
                if random.random() < 0.7:
                    current_date += timedelta(days=1)
                    continue

            route = random.choice(ROUTE_CORRIDORS)
            origin_lat, origin_lon = route["origin"]
            dest_lat, dest_lon = route["dest"]

            # Slightly offset from depot
            start_lat = jitter(depot_lat, 0.01)
            start_lon = jitter(depot_lon, 0.01)

            n_pings = random.randint(20, 60)
            waypoints = interpolate_points(
                start_lat, start_lon, dest_lat, dest_lon, n_pings
            )

            # Inject route deviation
            if "route_deviation" in fraud_types and random.random() < 0.4:
                detour_start = random.randint(5, n_pings // 2)
                detour_end = detour_start + random.randint(3, 8)
                detour_lat = dest_lat + random.uniform(-0.05, 0.05)
                detour_lon = dest_lon + random.uniform(-0.05, 0.05)
                for j in range(detour_start, min(detour_end, len(waypoints))):
                    waypoints[j] = (
                        jitter(detour_lat, 0.005),
                        jitter(detour_lon, 0.005),
                    )

            departure_hour = random.randint(6, 9)
            current_ts = current_date.replace(
                hour=departure_hour, minute=random.randint(0, 59)
            )

            # After-hours movement
            if "after_hours" in fraud_types and random.random() < 0.3:
                current_ts = current_date.replace(hour=random.randint(21, 23))

            for lat, lon in waypoints:
                lat = jitter(lat, 0.001)
                lon = jitter(lon, 0.001)

                # Excessive idling: occasional zero-speed with ignition on
                if "excessive_idling" in fraud_types and random.random() < 0.15:
                    idle_duration = random.randint(10, 45)
                    for _ in range(idle_duration):
                        traces.append({
                            "vehicle_id": vid,
                            "timestamp":  current_ts.strftime("%Y-%m-%d %H:%M:%S"),
                            "lat":        round(lat, 6),
                            "lon":        round(lon, 6),
                            "speed_kmh":  0.0,
                            "ignition":   True,
                        })
                        current_ts += timedelta(minutes=1)
                    continue

                speed = round(random.uniform(30, 110), 1)
                traces.append({
                    "vehicle_id": vid,
                    "timestamp":  current_ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "lat":        round(lat, 6),
                    "lon":        round(lon, 6),
                    "speed_kmh":  speed,
                    "ignition":   True,
                })
                current_ts += timedelta(minutes=random.randint(2, 8))

            current_date += timedelta(days=random.randint(1, 3))

    return traces


# ---------------------------------------------------------------------------
# Route assignment generator
# ---------------------------------------------------------------------------

def generate_route_assignments(vehicles, start_date, n_days):
    assignments = []
    route_counter = 1

    for vehicle in vehicles:
        vid = vehicle["vehicle_id"]
        current_date = start_date
        while current_date < start_date + timedelta(days=n_days):
            if current_date.weekday() >= 5:
                current_date += timedelta(days=1)
                continue
            if random.random() < 0.25:
                current_date += timedelta(days=1)
                continue

            route = random.choice(ROUTE_CORRIDORS)
            waypoints = interpolate_points(
                route["origin"][0], route["origin"][1],
                route["dest"][0],   route["dest"][1],
                5,
            )

            assignments.append({
                "route_id":              f"RT-{route_counter:05d}",
                "vehicle_id":            vid,
                "date":                  current_date.strftime("%Y-%m-%d"),
                "origin":                route["name"].split("–")[0].strip(),
                "destination":           route["name"].split("–")[-1].strip(),
                "waypoints":             json.dumps(
                    [{"lat": round(p[0], 5), "lon": round(p[1], 5)}
                     for p in waypoints]
                ),
                "expected_km":           route["km"] + random.uniform(-2, 2),
                "expected_duration_min": int(route["km"] / 60 * 60 + random.uniform(5, 20)),
            })

            route_counter += 1
            current_date += timedelta(days=random.randint(1, 3))

    return assignments


# ---------------------------------------------------------------------------
# CSV writers
# ---------------------------------------------------------------------------

def write_csv(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Written: {path} ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Phantom Fleet data simulator")
    parser.add_argument("--vehicles",   type=int,   default=80,   help="Number of vehicles")
    parser.add_argument("--days",       type=int,   default=90,   help="Simulation period in days")
    parser.add_argument("--fraud-rate", type=float, default=0.12, help="Proportion of vehicles with fraud (0–1)")
    args = parser.parse_args()

    start_date = datetime(2024, 1, 1)

    print(f"\nThe Phantom Fleet — Data Simulator")
    print(f"Vehicles: {args.vehicles} | Days: {args.days} | Fraud rate: {args.fraud_rate:.0%}\n")

    print("Generating vehicles...")
    vehicles = generate_vehicles(args.vehicles)

    print("Assigning fraud labels...")
    fraud_map = assign_fraud_labels(vehicles, args.fraud_rate)
    n_fraud = len(fraud_map)
    print(f"  Fraud vehicles: {n_fraud} ({n_fraud / args.vehicles:.0%})")
    for vid, types in list(fraud_map.items())[:5]:
        print(f"    {vid}: {', '.join(types)}")
    if n_fraud > 5:
        print(f"    ... and {n_fraud - 5} more")

    print("\nGenerating fuel transactions...")
    fuel_txns = generate_fuel_transactions(vehicles, fraud_map, start_date, args.days)

    print("Generating GPS traces...")
    gps_traces = generate_gps_traces(vehicles, fraud_map, start_date, args.days)

    print("Generating route assignments...")
    routes = generate_route_assignments(vehicles, start_date, args.days)

    print("\nWriting CSV files...")
    write_csv("data/raw/vehicles.csv", vehicles, list(vehicles[0].keys()))
    write_csv("data/raw/fuel_transactions.csv", fuel_txns, list(fuel_txns[0].keys()))
    write_csv("data/raw/gps_traces.csv", gps_traces, list(gps_traces[0].keys()))
    write_csv("data/raw/route_assignments.csv", routes, list(routes[0].keys()))

    # Write fraud ground truth for evaluation
    fraud_truth = [
        {"vehicle_id": vid, "fraud_types": "|".join(types)}
        for vid, types in fraud_map.items()
    ]
    write_csv("data/raw/fraud_ground_truth.csv", fraud_truth, ["vehicle_id", "fraud_types"])

    print(f"\nSimulation complete.")
    print(f"  Vehicles:          {len(vehicles)}")
    print(f"  Fuel transactions: {len(fuel_txns)}")
    print(f"  GPS pings:         {len(gps_traces)}")
    print(f"  Route assignments: {len(routes)}")
    print(f"  Fraud vehicles:    {n_fraud}")


if __name__ == "__main__":
    main()
