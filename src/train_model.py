"""Train, tune, compare and evaluate. Run: python -m src.train_model"""
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from .preprocessing import CAT, FEATURES, NUM, ROOT, load

GRID = {
    "logistic_regression": [LogisticRegression(C=c, class_weight="balanced", max_iter=1000) for c in (0.1, 1)],
    "decision_tree": [DecisionTreeClassifier(max_depth=d, min_samples_leaf=20, class_weight="balanced",
                      random_state=42) for d in (6, 10, 14)],
    "random_forest": [RandomForestClassifier(n_estimators=60, max_depth=d, min_samples_leaf=5, max_samples=0.3,
                      class_weight="balanced_subsample", random_state=42, n_jobs=-1) for d in (12, 18)],
}

def pipeline(model):
    prep = ColumnTransformer([("num", StandardScaler(), NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return Pipeline([("prep", prep), ("model", model)])

def metrics(y, score, threshold):
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, score),
            "pr_auc": average_precision_score(y, score), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

def main():
    train, info_train = load("fraudTrain.csv")
    test, info_test = load("fraudTest.csv")
    train = train.sort_values("trans_date_trans_time")
    cut = int(len(train) * 0.8)
    fit, val = train.iloc[:cut], train.iloc[cut:]
    rows, models, thresholds = [], {}, {}
    for name, candidates in GRID.items():
        best = None
        for est in candidates:
            p = pipeline(est).fit(fit[FEATURES], fit.is_fraud)
            s = p.predict_proba(val[FEATURES])[:, 1]
            ap = average_precision_score(val.is_fraud, s)
            print(name, est.get_params().get("C", est.get_params().get("max_depth")), round(ap, 4), flush=True)
            if best is None or ap > best[0]:
                best = (ap, p, s)
        _, p, s = best
        pr, rc, th = precision_recall_curve(val.is_fraud, s)
        t = float(th[np.argmax(2 * pr[:-1] * rc[:-1] / (pr[:-1] + rc[:-1] + 1e-12))])
        models[name], thresholds[name] = p, t
        joblib.dump({"pipeline": p, "threshold": t}, ROOT / f"models/{name}.pkl", compress=3)
        rows.append({"model": name, "split": "validation", "threshold": t, **metrics(val.is_fraud, s, t)})
    winner = max(rows, key=lambda r: r["pr_auc"])["model"]
    joblib.dump({"pipeline": models[winner], "threshold": thresholds[winner], "name": winner},
                ROOT / "models/best_model.pkl", compress=3)
    figs = {k: plt.subplots(figsize=(7, 5)) for k in ("roc", "pr")}
    for name, p in models.items():
        s = p.predict_proba(test[FEATURES])[:, 1]
        t = thresholds[name]
        rows.append({"model": name, "split": "test", "threshold": t, **metrics(test.is_fraud, s, t)})
        RocCurveDisplay.from_predictions(test.is_fraud, s, name=name, ax=figs["roc"][1])
        PrecisionRecallDisplay.from_predictions(test.is_fraud, s, name=name, ax=figs["pr"][1])
        ConfusionMatrixDisplay.from_predictions(test.is_fraud, s >= t, values_format="d", cmap="Blues")
        plt.title(name)
        plt.savefig(ROOT / f"visualizations/confusion_matrices/{name}.png", dpi=120)
        plt.close()
    for k, (f, _) in figs.items():
        f.savefig(ROOT / f"visualizations/roc_curves/{k}.png", dpi=120)
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "reports/model_comparison.csv", index=False)
    res[res.split == "test"].set_index("model")[["precision", "recall", "f1", "pr_auc"]].plot.bar(rot=0)
    plt.tight_layout()
    plt.savefig(ROOT / "visualizations/model_comparison/test_metrics.png", dpi=120)
    train.is_fraud.value_counts().plot.bar(logy=True, title="Training class distribution (log)")
    plt.savefig(ROOT / "visualizations/model_comparison/class_distribution.png", dpi=120)
    meta = {"best": winner, "data": [info_train, info_test], "fit_rows": len(fit), "val_rows": len(val),
            "train_fraud": int(train.is_fraud.sum()), "test_fraud": int(test.is_fraud.sum())}
    (ROOT / "reports/metadata.json").write_text(json.dumps(meta, indent=2))
    (ROOT / "reports/evaluation_report.txt").write_text(
        f"Selected by validation PR-AUC: {winner}\n\n{res.round(4).to_string(index=False)}\n\n{json.dumps(meta, indent=2)}\n")
    print(res.round(4).to_string(index=False)); print(meta)

if __name__ == "__main__":
    main()
