import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from metrics import evaluate_scores
from model import TCNAutoencoder
from preprocess import create_windows, load_scaler, transform_df
from sklearn.metrics import f1_score, precision_score, recall_score
from train import score_windows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate held-out channel scales and dual fast+EMA thresholds "
            "on clean validation laps (no retraining needed)."
        )
    )
    parser.add_argument("--model", type=Path, default=Path("training/tcn_ae.pt"))
    parser.add_argument("--scaler", type=Path, default=Path("training/scaler.json"))
    parser.add_argument("--val-data", type=Path, default=Path("data/faults/val.parquet"))
    parser.add_argument("--out", type=Path, default=Path("training/threshold.json"))
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--score-k", type=int, default=1)
    parser.add_argument("--smooth-k", type=int, default=5)
    parser.add_argument("--ema-alpha", type=float, default=0.35)
    parser.add_argument("--q-fast", type=float, default=0.9992)
    parser.add_argument("--q-ema", type=float, default=0.99)
    parser.add_argument("--min-consec", type=int, default=3)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


def compute_dual_scores(
    ch_err_fast: np.ndarray,
    ch_err_smooth: np.ndarray,
    meta: pd.DataFrame,
    ch_scale: np.ndarray,
    ch_scale_smooth: np.ndarray,
    ema_alpha: float,
    fast_threshold: float,
    ema_threshold: float,
    min_consec: int,
) -> tuple[np.ndarray, np.ndarray]:
    ratios_fast = ch_err_fast / ch_scale
    ratios_smooth = ch_err_smooth / ch_scale_smooth

    n = len(ratios_fast)
    scores = np.zeros(n, dtype=np.float32)
    preds = np.zeros(n, dtype=np.int64)

    for _, grp in meta.groupby("scenario_id", sort=False):
        idx = grp.index.to_numpy()
        ema = np.zeros(ratios_smooth.shape[1], dtype=np.float32)
        consec = 0
        for i in idx:
            ema = ema_alpha * ratios_smooth[i] + (1.0 - ema_alpha) * ema
            r_fast = float(ratios_fast[i].max()) / fast_threshold
            r_ema = float(ema.max()) / ema_threshold
            scores[i] = max(r_fast, r_ema)
            if r_fast >= 1.0:
                consec += 1
                preds[i] = 1
            elif r_ema >= 1.0:
                consec += 1
                if consec >= min_consec:
                    preds[i] = 1
            else:
                consec = 0

    return scores, preds


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    val_df = pd.read_parquet(args.val_data)
    scaler = load_scaler(str(args.scaler))
    val_scaled = transform_df(val_df, scaler)
    X_val, y_val, meta_val = create_windows(
        val_scaled, window_size=args.window_size, stride=1
    )

    model = TCNAutoencoder(
        in_features=X_val.shape[-1],
        window_size=args.window_size,
    ).to(device)
    model.load_state_dict(
        torch.load(args.model, map_location=device, weights_only=True)
    )
    model.eval()

    ch_err_fast = score_windows(model, X_val, device, k=args.score_k)
    ch_err_smooth = score_windows(model, X_val, device, k=args.smooth_k)

    # Calibrate strictly on held-out clean validation scenarios (all y == 0).
    clean_sids = {
        sid
        for sid, grp in meta_val.groupby("scenario_id", sort=False)
        if (y_val[grp.index.to_numpy()] == 0).all()
    }
    clean_mask = meta_val["scenario_id"].isin(clean_sids).to_numpy()

    ch_scale = np.maximum(np.quantile(ch_err_fast[clean_mask], 0.99, axis=0), 1e-6)
    ch_scale_smooth = np.maximum(
        np.quantile(ch_err_smooth[clean_mask], 0.995, axis=0), 1e-6
    )

    ratios_fast_clean = ch_err_fast[clean_mask] / ch_scale
    fast_threshold = float(np.quantile(ratios_fast_clean.max(axis=1), args.q_fast))

    ratios_smooth = ch_err_smooth / ch_scale_smooth
    ema_clean_vals: list[float] = []
    for _, grp in meta_val[clean_mask].groupby("scenario_id", sort=False):
        ema = np.zeros(ratios_smooth.shape[1], dtype=np.float32)
        for i in grp.index.to_numpy():
            ema = args.ema_alpha * ratios_smooth[i] + (1.0 - args.ema_alpha) * ema
            ema_clean_vals.append(float(ema.max()))
    ema_threshold = float(np.quantile(ema_clean_vals, args.q_ema))

    cfg = {
        "mode": "dual_ema",
        "threshold": 1.0,
        "ch_scale": ch_scale.tolist(),
        "ch_scale_smooth": ch_scale_smooth.tolist(),
        "window_size": args.window_size,
        "score_k": args.score_k,
        "smooth_k": args.smooth_k,
        "ema_alpha": args.ema_alpha,
        "fast_threshold": fast_threshold,
        "ema_threshold": ema_threshold,
        "min_consec": args.min_consec,
    }
    args.out.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    scores, preds = compute_dual_scores(
        ch_err_fast,
        ch_err_smooth,
        meta_val,
        ch_scale,
        ch_scale_smooth,
        args.ema_alpha,
        fast_threshold,
        ema_threshold,
        args.min_consec,
    )
    res = evaluate_scores(scores, y_val, meta_val, 1.0)
    p = precision_score(y_val, preds, zero_division=0)
    r = recall_score(y_val, preds, zero_division=0)
    f1 = f1_score(y_val, preds, zero_division=0)
    clean_fp = float(preds[clean_mask].mean())

    print(f"Saved calibrated config to {args.out}")
    print(
        f"[VAL dual_ema] P={p:.3f}, R={r:.3f}, F1={f1:.4f}, "
        f"PR-AUC={res['pr_auc']:.4f}, clean_fp={clean_fp:.4f}"
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
