from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score


def evaluate_scores(
    scores: np.ndarray,
    y_true: np.ndarray,
    meta_df: pd.DataFrame,
    threshold: float,
    preds: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute PR-AUC, F1, P/R, clean-lap FP rate, and per-fault Time-to-Detect (TTD)."""
    scores = np.asarray(scores, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    if preds is None:
        preds = (scores >= threshold).astype(np.int64)
    else:
        preds = np.asarray(preds, dtype=np.int64)

    df = meta_df.reset_index(drop=True).copy()
    df["y"] = y_true
    df["pred"] = preds

    clean_fps, clean_total = 0, 0
    fault_ttds: dict[str, list[float | None]] = defaultdict(list)

    for _, grp in df.groupby("scenario_id", sort=False):
        fault_rows = grp[grp["y"] == 1]
        if fault_rows.empty:
            clean_fps += int(grp["pred"].sum())
            clean_total += len(grp)
            continue

        ftype = str(fault_rows["fault_type"].iloc[0])
        hits = fault_rows[fault_rows["pred"] == 1]
        ttd = (
            float(hits["time_s"].iloc[0] - fault_rows["time_s"].iloc[0])
            if not hits.empty
            else None
        )
        fault_ttds[ftype].append(ttd)

    per_fault = {}
    for ftype, ttds in sorted(fault_ttds.items()):
        detected = [t for t in ttds if t is not None]
        per_fault[ftype] = {
            "detected": f"{len(detected)}/{len(ttds)}",
            "mean_ttd_s": round(float(np.mean(detected)), 2) if detected else None,
        }

    tp = int(((preds == 1) & (y_true == 1)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    pr_auc = (
        round(float(average_precision_score(y_true, scores)), 4)
        if len(np.unique(y_true)) >= 2
        else None
    )

    return {
        "windows": len(y_true),
        "pr_auc": pr_auc,
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "clean_fp_rate": round(clean_fps / max(clean_total, 1), 4),
        "per_fault": per_fault,
    }


def summarize_latency(latencies_ms: list[float] | np.ndarray) -> dict[str, Any] | None:
    """Compute latency percentiles and real-time throughput checks (10 Hz / 100 Hz)."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    if arr.size == 0:
        return None
    p50, p95, p99 = np.percentile(arr, [50, 95, 99])
    mean_ms = float(arr.mean())
    max_hz = 1000.0 / max(mean_ms, 1e-9)
    return {
        "count": int(arr.size),
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(p50), 3),
        "p95_ms": round(float(p95), 3),
        "p99_ms": round(float(p99), 3),
        "max_hz": round(max_hz, 1),
        "ok_10hz": bool(p99 < 100.0),
        "ok_100hz": bool(p99 < 10.0),
    }
