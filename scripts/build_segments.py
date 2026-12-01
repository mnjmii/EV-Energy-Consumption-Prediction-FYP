"""
STEP 2 - Build the modelling table from the TUM BMW i3 measurement data.

What it does (no model training here):
  1. Reads every TripA*/TripB*.csv (raw 0.1 s data).
  2. Fixes known header problems (e.g. 'Velocity [km/h]]]' in TripB38).
  3. Cuts each trip into ~1 km road segments.
  4. Calculates one row per segment: features + target (kWh/km).
  5. Saves segments.csv (the table you will model) and trip_summary.csv.

How to run (from the folder that contains this script):
    python build_segments.py "path/to/Measurement_Data"

Energy is calculated from the battery:  P = Voltage x Current.
In this dataset discharging current is NEGATIVE, so energy used = -sum(V*I*dt).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

SEGMENT_KM = 1.0          # length of one segment
MIN_SEGMENT_KM = 0.8      # drop the short leftover piece at the end of a trip
EXCLUDE_TRIPS = {"TripB04", "TripB09"}  # negative total energy + large gaps -> unreliable (see report)

COLS = {
    "Time [s]": "t",
    "Velocity [km/h]": "speed",
    "Elevation [m]": "elev",
    "Longitudinal Acceleration [m/s^2]": "acc",
    "Battery Voltage [V]": "volt",
    "Battery Current [A]": "curr",
    "SoC [%]": "soc",
    "Ambient Temperature [°C]": "temp",
}


def load_trip(path):
    df = pd.read_csv(path, sep=";", encoding="latin-1")
    df.columns = [c.strip().replace("]]]", "]") for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]          # some winter files repeat a column name
    df = df[list(COLS)].rename(columns=COLS)
    df = df.interpolate(limit=50, limit_direction="both")  # fill short gaps only (<= 5 s)
    df["dt"] = df["t"].diff().fillna(0).clip(lower=0, upper=1.0)
    df["dist_m"] = (df["speed"] / 3.6 * df["dt"]).cumsum()
    df["energy_kwh"] = (-(df["volt"] * df["curr"]) * df["dt"]).cumsum() / 3.6e6
    return df


def make_segments(df, trip):
    df["seg"] = (df["dist_m"] // (SEGMENT_KM * 1000)).astype(int)
    rows = []
    for seg_id, g in df.groupby("seg"):
        dist_km = (g["dist_m"].iloc[-1] - g["dist_m"].iloc[0]) / 1000
        if dist_km < MIN_SEGMENT_KM or g[["speed", "elev", "soc", "temp", "curr"]].isna().any().any():
            continue
        energy = g["energy_kwh"].iloc[-1] - g["energy_kwh"].iloc[0]
        rows.append({
            "trip_id": trip,
            "season": "summer" if trip.startswith("TripA") else "winter",
            "segment": seg_id,
            # ---- features ----
            "avg_speed_kmh": g["speed"].mean(),
            "speed_std_kmh": g["speed"].std(),
            "avg_pos_accel_ms2": g["acc"].clip(lower=0).mean(),
            "avg_abs_accel_ms2": g["acc"].abs().mean(),
            "soc_start_pct": g["soc"].iloc[0],
            "ambient_temp_c": g["temp"].mean(),
            "gradient_pct": (g["elev"].iloc[-1] - g["elev"].iloc[0]) / (dist_km * 1000) * 100,
            "dist_into_trip_km": g["dist_m"].iloc[0] / 1000,
            # ---- target ----
            "segment_km": dist_km,
            "energy_kwh": energy,
            "kwh_per_km": energy / dist_km,
        })
    return rows


def main(folder):
    files = sorted(glob.glob(os.path.join(folder, "Trip*.csv")))
    if not files:
        sys.exit(f"No Trip*.csv files found in {folder}")
    all_rows, summary = [], []
    for f in files:
        trip = os.path.basename(f)[:-4]
        df = load_trip(f)
        total_km = df["dist_m"].iloc[-1] / 1000
        total_kwh = df["energy_kwh"].iloc[-1]
        summary.append({"trip_id": trip, "km": total_km, "kwh": total_kwh,
                        "kwh_per_km": total_kwh / total_km, "excluded": trip in EXCLUDE_TRIPS})
        if trip not in EXCLUDE_TRIPS:
            all_rows += make_segments(df, trip)

    seg = pd.DataFrame(all_rows)
    pd.DataFrame(summary).to_csv("trip_summary.csv", index=False)
    seg.to_csv("segments.csv", index=False)

    print(f"Trips read: {len(files)} | used: {seg['trip_id'].nunique()} | excluded: {sorted(EXCLUDE_TRIPS)}")
    print(f"Segments (rows for modelling): {len(seg)}")
    print("\nTarget kWh/km:")
    print(seg["kwh_per_km"].describe().round(3).to_string())
    print("\nSegments per season:")
    print(seg["season"].value_counts().to_string())
    print("\nSaved: segments.csv, trip_summary.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
