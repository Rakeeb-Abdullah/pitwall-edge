import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

FEATURE_COLS = ["speed", "rpm", "throttle", "n_gear", "brake", "brake_temp_c"]


def fit_scaler(
    train_df: pd.DataFrame,
    feature_cols: list[str] = FEATURE_COLS,
    save_path: str | Path | None = None,
) -> dict[str, Any]:

    arr = train_df[feature_cols].to_numpy(dtype=np.float64)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)

    scaler: dict[str, Any] = {
        "feature_cols": list(feature_cols),
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(scaler, indent=2))
    return scaler


def load_scaler(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def transform_df(df: pd.DataFrame, scaler: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    cols: list[str] = scaler["feature_cols"]
    mean = np.asarray(scaler["mean"], dtype=np.float64)
    std = np.asarray(scaler["std"], dtype=np.float64)

    scaled = ((out[cols].to_numpy(dtype=np.float64) - mean) / std).astype(np.float32)
    for i, col in enumerate(cols):
        out[col] = scaled[:, i]
    return out


def create_windows(
    df: pd.DataFrame,
    feature_cols: list[str] = FEATURE_COLS,
    window_size: int = 30,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    meta_list: list[pd.DataFrame] = []

    for _, grp in df.groupby("scenario_id", sort=False):
        grp = grp.sort_values("time_s").reset_index(drop=True)
        if len(grp) < window_size:
            continue

        arr_x = grp[feature_cols].to_numpy(dtype=np.float32)
        windows = sliding_window_view(
            arr_x, window_shape=(window_size, arr_x.shape[1])
        )[:, 0, :, :]
        windows = windows[::stride]

        end_indices = np.arange(window_size - 1, len(arr_x), stride)
        labels = grp["is_anomaly"].to_numpy(dtype=np.int64)[end_indices]
        meta = grp[["scenario_id", "fault_type", "time_s"]].iloc[end_indices].copy()

        x_list.append(windows)
        y_list.append(labels)
        meta_list.append(meta)

    if not x_list:
        raise ValueError("No valid windows created. Check window_size vs lap lengths.")

    X = np.concatenate(x_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    meta_df = pd.concat(meta_list, ignore_index=True)
    return X, y, meta_df


if __name__ == "__main__":
    train_df = pd.read_parquet("data/processed/train.parquet")
    val_df = pd.read_parquet("data/faults/val.parquet")

    scaler = fit_scaler(train_df, FEATURE_COLS, save_path="training/scaler.json")
    train_scaled = transform_df(train_df, scaler)
    val_scaled = transform_df(val_df, scaler)

    X_train, y_train, meta_train = create_windows(
        train_scaled, window_size=30, stride=1
    )
    X_val, y_val, meta_val = create_windows(val_scaled, window_size=30, stride=1)

    print(f"X_train: {X_train.shape}, dtype={X_train.dtype}, anomalies={y_train.sum()}")
    print(f"X_train channel means: {X_train.mean(axis=(0, 1)).round(3)}")
    print(f"X_train channel stds:  {X_train.std(axis=(0, 1)).round(3)}")
    print(f"X_val:   {X_val.shape}, meta rows={len(meta_val)}, anomalies={y_val.sum()}")
