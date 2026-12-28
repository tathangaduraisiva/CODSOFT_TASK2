"""Validated single-transaction prediction. Only load model files you trained yourself."""
import joblib
import pandas as pd
from .preprocessing import FEATURES, ROOT, add_features

def load_model():
    path = ROOT / "models/best_model.pkl"
    if not path.exists():
        raise FileNotFoundError("No trained model. Run: python -m src.train_model")
    return joblib.load(path)

def predict(bundle, tx):
    if not 0 < tx["amt"] <= 100000:
        raise ValueError("Amount must be between 0 and 100,000.")
    for k, lim in (("lat", 90), ("merch_lat", 90), ("long", 180), ("merch_long", 180)):
        if not -lim <= tx[k] <= lim:
            raise ValueError(f"{k} must be between -{lim} and {lim}.")
    if tx["city_pop"] < 1:
        raise ValueError("City population must be at least 1.")
    df = pd.DataFrame([tx])
    for k in ("trans_date_trans_time", "dob"):
        df[k] = pd.to_datetime(df[k])
    if df.dob[0] >= df.trans_date_trans_time[0]:
        raise ValueError("Date of birth must be before the transaction.")
    score = float(bundle["pipeline"].predict_proba(add_features(df)[FEATURES])[0, 1])
    return score >= bundle["threshold"], score
