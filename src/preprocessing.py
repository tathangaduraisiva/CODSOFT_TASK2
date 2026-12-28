"""Loading, validation and feature engineering shared by training, prediction and the app."""
import csv
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NUM = ["amt", "hour", "day", "month", "weekday", "age", "distance_km", "city_pop"]
CAT = ["category"]
FEATURES = NUM + CAT
RAW = ["trans_date_trans_time", "merchant", "category", "amt", "state", "lat", "long",
       "city_pop", "dob", "merch_lat", "merch_long", "is_fraud"]

def clean_prefix(path):
    """Count the data rows before the first structurally broken line."""
    with open(path, newline="", errors="replace") as f:
        reader = csv.reader(f)
        width = len(next(reader))
        n = 0
        for row in reader:
            if len(row) != width:
                return n, True
            n += 1
    return n, False

def load(name):
    path = ROOT / "dataset" / name
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. See README, 'Dataset setup'.")
    n, broken = clean_prefix(path)
    df = pd.read_csv(path, nrows=n, usecols=RAW + ["trans_num"])
    before = len(df)
    df = df.drop_duplicates("trans_num").drop(columns="trans_num").dropna()
    df["trans_date_trans_time"] = pd.to_datetime(df.trans_date_trans_time, errors="coerce")
    df["dob"] = pd.to_datetime(df.dob, errors="coerce")
    ok = (df.trans_date_trans_time.notna() & df.dob.notna() & (df.amt > 0) & df.is_fraud.isin([0, 1])
          & df.lat.between(-90, 90) & df.merch_lat.between(-90, 90)
          & df.long.between(-180, 180) & df.merch_long.between(-180, 180))
    df = df[ok].reset_index(drop=True)
    info = {"file": name, "rows_used": len(df), "stopped_at_corruption": broken,
            "rows_removed": before - len(df)}
    return add_features(df), info

def add_features(df):
    df = df.copy()
    t = df.trans_date_trans_time
    df["hour"], df["day"], df["month"], df["weekday"] = t.dt.hour, t.dt.day, t.dt.month, t.dt.weekday
    df["age"] = (t - df.dob).dt.days // 365.25
    a, b, c, d = (np.radians(df[k]) for k in ("lat", "long", "merch_lat", "merch_long"))
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    df["distance_km"] = 12742 * np.arcsin(np.sqrt(h))
    return df
