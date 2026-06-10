"""
Anomaly detection over database telemetry.

Two complementary detectors:
  1. Robust rolling z-score per metric (median + MAD) -- catches a single
     metric leaving its recent seasonal baseline. Interpretable, per-signal.
  2. Isolation Forest on all metrics jointly -- catches multivariate
     anomalies where each metric alone looks borderline.

Both are scored against the injected incident labels (precision / recall),
so the repo proves the detector works rather than just drawing red dots.
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
METRICS = ["query_latency_p95_ms", "active_connections",
           "cache_hit_ratio", "replication_lag_sec"]


def rolling_zscore_flags(df, window=288, z=4.0):
    """288 samples = 1 day at 5-min cadence. MAD-based, robust to spikes."""
    flags = pd.Series(False, index=df.index)
    for m in METRICS:
        med = df[m].rolling(window, min_periods=window // 2).median()
        mad = (df[m] - med).abs().rolling(window, min_periods=window // 2).median()
        robust_z = 0.6745 * (df[m] - med) / mad.replace(0, np.nan)
        flags |= robust_z.abs() > z
    return flags.fillna(False)


def isolation_forest_flags(df, contamination=0.03):
    X = df[METRICS].values
    iso = IsolationForest(contamination=contamination, random_state=42, n_estimators=200)
    pred = iso.fit_predict(X)
    return pd.Series(pred == -1, index=df.index)


def main():
    df = pd.read_csv(f"{ROOT}/data/metrics.csv", parse_dates=["ts"])
    y = df["is_incident"].values

    df["flag_zscore"] = rolling_zscore_flags(df).values
    df["flag_iforest"] = isolation_forest_flags(df).values
    df["flag_any"] = df["flag_zscore"] | df["flag_iforest"]

    report = {}
    for col in ["flag_zscore", "flag_iforest", "flag_any"]:
        report[col] = {
            "precision": round(precision_score(y, df[col], zero_division=0), 3),
            "recall": round(recall_score(y, df[col], zero_division=0), 3),
            "alerts": int(df[col].sum()),
        }

    os.makedirs(f"{ROOT}/artifacts", exist_ok=True)
    df.to_csv(f"{ROOT}/artifacts/scored.csv", index=False)
    with open(f"{ROOT}/artifacts/detection_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
