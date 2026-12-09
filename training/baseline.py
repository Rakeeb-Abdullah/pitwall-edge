import json

import numpy as np
import pandas as pd
from metrics import evaluate_scores
from preprocess import create_windows, load_scaler, transform_df


def zscore_scores(X: np.ndarray) -> np.ndarray:
    """Max absolute Z-score across channels at the latest timestep."""
    return np.abs(X[:, -1, :]).max(axis=1)


if __name__ == "__main__":
    scaler = load_scaler("training/scaler.json")
    train_df = transform_df(pd.read_parquet("data/processed/train.parquet"), scaler)
    val_df = transform_df(pd.read_parquet("data/faults/val.parquet"), scaler)

    X_train, _, _ = create_windows(train_df, window_size=30, stride=1)
    X_val, y_val, meta_val = create_windows(val_df, window_size=30, stride=1)

    threshold = float(np.quantile(zscore_scores(X_train), 0.995))
    results = evaluate_scores(zscore_scores(X_val), y_val, meta_val, threshold)

    print(f"Threshold (99.5th pct train): {threshold:.3f}")
    print(json.dumps(results, indent=2))
