"""
Simulate 14 days of database telemetry at 5-minute resolution, with a
handful of injected incidents (the ground truth the detector must catch):

  - a latency spike storm (slow query / lock contention)
  - a connection-pool exhaustion event
  - a cache-hit-ratio collapse (cold cache after failover)
  - a replication-lag blowout

Metrics carry realistic daily/weekly seasonality so a naive threshold
would false-alarm on normal peaks -- which is why we use the detectors
in src/detect.py instead.
"""
import os

import numpy as np
import pandas as pd

RNG = np.random.default_rng(7)
HERE = os.path.dirname(os.path.abspath(__file__))

FREQ_MIN = 5
DAYS = 14


def simulate():
    idx = pd.date_range("2026-05-01", periods=DAYS * 24 * 60 // FREQ_MIN,
                        freq=f"{FREQ_MIN}min")
    t = np.arange(len(idx))
    hour = np.asarray(idx.hour + idx.minute / 60)
    weekday_arr = np.asarray(idx.dayofweek)
    # business-hours daily load curve
    daily = 1 + 0.6 * np.exp(-((hour - 14) ** 2) / 18)
    weekday = np.where(weekday_arr < 5, 1.0, 0.55)
    load = daily * weekday

    df = pd.DataFrame(index=idx)
    df["query_latency_p95_ms"] = 40 * load + RNG.normal(0, 4, len(idx))
    df["active_connections"] = (60 * load + RNG.normal(0, 6, len(idx))).clip(1)
    df["cache_hit_ratio"] = (0.985 - 0.01 * load + RNG.normal(0, 0.004, len(idx))).clip(0, 1)
    df["replication_lag_sec"] = np.abs(RNG.normal(0.8, 0.4, len(idx)))

    anomaly = np.zeros(len(idx), dtype=int)

    def window(day, start_h, dur_h):
        lo = (day * 24 + start_h) * 60 // FREQ_MIN
        hi = lo + dur_h * 60 // FREQ_MIN
        return slice(lo, hi)

    # incident 1: latency spike storm (day 3, 2h)
    s = window(3, 10, 2)
    df.iloc[s, df.columns.get_loc("query_latency_p95_ms")] *= RNG.uniform(3, 5, len(df.iloc[s]))
    anomaly[s] = 1
    # incident 2: connection exhaustion (day 6, 1h)
    s = window(6, 15, 1)
    df.iloc[s, df.columns.get_loc("active_connections")] *= RNG.uniform(3, 4, len(df.iloc[s]))
    anomaly[s] = 1
    # incident 3: cache collapse after failover (day 9, 3h)
    s = window(9, 2, 3)
    df.iloc[s, df.columns.get_loc("cache_hit_ratio")] *= RNG.uniform(0.6, 0.75, len(df.iloc[s]))
    anomaly[s] = 1
    # incident 4: replication lag blowout (day 12, 1.5h)
    s = window(12, 20, 1)
    df.iloc[s, df.columns.get_loc("replication_lag_sec")] += RNG.uniform(30, 90, len(df.iloc[s]))
    anomaly[s] = 1

    df["is_incident"] = anomaly
    df = df.round(4)
    return df.reset_index(names="ts")


if __name__ == "__main__":
    df = simulate()
    df.to_csv(f"{HERE}/metrics.csv", index=False)
    print(f"Wrote {len(df):,} samples over {DAYS} days · "
          f"{df.is_incident.sum()} incident samples injected")
