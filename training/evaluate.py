import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from calibrate import compute_dual_scores
from metrics import evaluate_scores
from model import TCNAutoencoder
from preprocess import create_windows, load_scaler, transform_df
from train import score_windows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load trained TCNAutoencoder and evaluate/tune it on a dataset."
    )
    parser.add_argument("--model", type=Path, default=Path("training/tcn_ae.pt"))
    parser.add_argument(
        "--threshold-config", type=Path, default=Path("training/threshold.json")
    )
    parser.add_argument("--scaler", type=Path, default=Path("training/scaler.json"))
    parser.add_argument("--data", type=Path, default=Path("data/faults/val.parquet"))
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--smooth-win",
        type=int,
        default=1,
        help="Rolling window length for smoothing scores (1 = no smoothing).",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Sweep candidate thresholds on the loaded scores to find best F1.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


def smooth_scores(scores: np.ndarray, win: int) -> np.ndarray:
    if win <= 1:
        return scores
    kernel = np.ones(win, dtype=np.float64) / win
    padded = np.pad(scores, (win - 1, 0), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def print_confusion(
    scores: np.ndarray, y: np.ndarray, thresh: float, label: str
) -> None:
    preds = (scores >= thresh).astype(int)
    tp = int(((preds == 1) & (y == 1)).sum())
    fp = int(((preds == 1) & (y == 0)).sum())
    fn = int(((preds == 0) & (y == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    print(
        f"[{label}] thresh={thresh:.4f} | P={precision:.3f}, R={recall:.3f} "
        f"| TP={tp}, FP={fp}, FN={fn}"
    )


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    thresh_cfg = json.loads(args.threshold_config.read_text(encoding="utf-8"))
    threshold = float(thresh_cfg["threshold"])
    ch_scale = np.asarray(thresh_cfg["ch_scale"], dtype=np.float32)
    window_size = int(thresh_cfg.get("window_size", 30))
    score_k = int(thresh_cfg.get("score_k", 1))

    df = pd.read_parquet(args.data)
    scaler = load_scaler(str(args.scaler))
    scaled = transform_df(df, scaler)
    X, y, meta = create_windows(scaled, window_size=window_size, stride=1)

    model = TCNAutoencoder(
        in_features=X.shape[-1],
        window_size=window_size,
    ).to(device)
    state_dict = torch.load(args.model, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    mode = str(thresh_cfg.get("mode", "single"))
    ch_err = score_windows(model, X, device, k=score_k, batch_size=args.batch_size)
    if mode == "dual_ema":
        smooth_k = int(thresh_cfg.get("smooth_k", 5))
        ch_scale_smooth = np.asarray(thresh_cfg["ch_scale_smooth"], dtype=np.float32)
        ema_alpha = float(thresh_cfg["ema_alpha"])
        fast_threshold = float(thresh_cfg["fast_threshold"])
        ema_threshold = float(thresh_cfg["ema_threshold"])
        min_consec = int(thresh_cfg.get("min_consec", 1))

        ch_err_smooth = score_windows(
            model, X, device, k=smooth_k, batch_size=args.batch_size
        )
        scores, gated_preds = compute_dual_scores(
            ch_err,
            ch_err_smooth,
            meta,
            ch_scale,
            ch_scale_smooth,
            ema_alpha,
            fast_threshold,
            ema_threshold,
            min_consec,
        )
    else:
        raw_scores = (ch_err / ch_scale).max(axis=1)
        scores = smooth_scores(raw_scores, args.smooth_win)
        gated_preds = (scores >= threshold).astype(np.int64)

    results = evaluate_scores(scores, y, meta, threshold, preds=gated_preds)
    print(
        f"Device: {device} | Mode: {mode} | Windows: {len(X)} | "
        f"smooth_win={args.smooth_win} | Threshold: {threshold:.4f}"
    )
    print(
        f"[{mode}] P={results['precision']:.3f}, R={results['recall']:.3f}, "
        f"F1={results['f1']:.4f} | TP={results['tp']}, FP={results['fp']}, FN={results['fn']}"
    )
    print(json.dumps(results, indent=2))

    if args.sweep:
        candidates = np.unique(
            np.concatenate(
                [
                    np.quantile(scores, np.linspace(0.50, 0.999, 100)),
                    [threshold],
                ]
            )
        )
        best_f1 = -1.0
        best_th = threshold
        best_res = results
        for th in candidates:
            res = evaluate_scores(scores, y, meta, float(th))
            if res["f1"] > best_f1:
                best_f1 = float(res["f1"])
                best_th = float(th)
                best_res = res

        print("\n--- Best F1 on this split ---")
        print_confusion(scores, y, best_th, "best_f1")
        print(json.dumps(best_res, indent=2))


if __name__ == "__main__":
    main()
