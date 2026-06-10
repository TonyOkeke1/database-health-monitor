# Database Health Monitor

Anomaly detection for database telemetry. Streams 14 days of metrics (p95 latency, active connections, cache hit ratio, replication lag), detects incidents with two complementary methods, and surfaces them on a dark live dashboard — scored against known incidents so detection quality is **measured, not eyeballed**.

This is the observability half of a DBA's job, built with a data-scientist's rigor about false positives.

---

## Detection results

Four incidents were injected into the telemetry (latency spike storm, connection-pool exhaustion, cache collapse after failover, replication-lag blowout). Both detectors are scored against those ground-truth labels:

| Detector | Precision | Recall | Alerts raised |
|---|---|---|---|
| **Rolling robust z-score** | **0.98** | **1.00** | 86 |
| Isolation Forest | 0.69 | 1.00 | 121 |

The rolling z-score catches every incident with a 2% false-positive rate. Isolation Forest also catches everything but fires more loosely — the honest trade-off between an interpretable per-metric detector and a multivariate one.

![Anomalies](images/anomalies.png)

---

## Why two detectors

- **Rolling robust z-score** (median + MAD over a 1-day window) — flags when a *single* metric leaves its recent seasonal baseline. Interpretable: you know exactly which signal tripped and by how much. Robust statistics (MAD, not stdev) so a spike doesn't inflate its own threshold.
- **Isolation Forest** — flags *multivariate* anomalies where each metric alone looks borderline but the combination is unusual. Catches correlated failures the per-metric view misses.

Real monitoring stacks run both: z-score for actionable, low-noise paging; Isolation Forest as a wider net for investigation.

---

## The seasonality trap

The metrics carry daily and weekly load curves on purpose. A naive static threshold (e.g. "alert if latency > 100ms") would page every afternoon at peak. The rolling baseline adapts to time-of-day, so it only fires on genuine deviations — which is why precision stays at 0.98 instead of drowning the on-call in noise.

---

## Stack

`Python` · `scikit-learn` · `pandas` · `Streamlit` · `Plotly` · time-series anomaly detection

---

## Run it

```bash
pip install -r requirements.txt
python data/simulate_metrics.py   # 14 days of telemetry + injected incidents
python src/detect.py              # score both detectors vs ground truth
streamlit run dashboard/app.py    # live dashboard
```

---

## Notes

- Swap `data/simulate_metrics.py` for a real feed (`pg_stat_statements`, CloudWatch RDS metrics, Prometheus) and the detectors run unchanged.
- The 1-day window (288 samples at 5-min cadence) is the tunable knob: shorter reacts faster but tolerates less seasonality; longer is steadier.
