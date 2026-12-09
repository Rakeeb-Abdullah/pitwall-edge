from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score


def evaluate_scores(
    scores: np.ndarray,
    y_true: np.ndarray,
    meta_df: pd.DataFrame,
    threshold: float,
) -> dict:
    """Compute PR-AUC, F1, clean-lap FP rate, and per-fault Time-to-Detect (TTD)."""
    preds = (scores >= threshold).astype(np.int64)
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

    return {
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "clean_fp_rate": round(clean_fps / max(clean_total, 1), 4),
        "per_fault": per_fault,
    }
