import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from metrics import evaluate_scores
from model import TCNAutoencoder
from preprocess import create_windows, load_scaler, transform_df
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def train(model: nn.Module, train_loader, device, epochs: int = 30):
    model.train()
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for i in range(epochs):
        total_loss = 0

        for (x,) in train_loader:
            x = x.to(device)
            optimizer.zero_grad()
            x_hat = model(x)
            loss = criterion(x, x_hat)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        print(f"Epoch:{i + 1}/{epochs} | Loss: {total_loss / len(train_loader)}")


def score_windows(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    k: int = 1,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X)),
        batch_size=batch_size,
        shuffle=False,
    )
    all_errs: list[np.ndarray] = []

    with torch.no_grad():
        for (x,) in loader:
            x = x.to(device)
            x_hat = model(x)
            per_ch_err, _ = model.compute_anomaly_score(x, x_hat, k=k)  # type: ignore
            ch_err = per_ch_err[:, -k:, :].mean(dim=1)  # shape: (B, 6)
            all_errs.append(ch_err.cpu().numpy())

    return np.concatenate(all_errs, axis=0)


if __name__ == "__main__":
    train_df = pd.read_parquet("data/processed/train.parquet")
    val_df = pd.read_parquet("data/faults/val.parquet")

    scaler = load_scaler("training/scaler.json")
    train_scaled = transform_df(train_df, scaler)
    val_scaled = transform_df(val_df, scaler)

    X_train, y_train, meta_train = create_windows(
        train_scaled, window_size=30, stride=1
    )
    X_val, y_val, meta_val = create_windows(val_scaled, window_size=30, stride=1)

    train_ds = TensorDataset(torch.from_numpy(X_train))
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    val_ds = TensorDataset(torch.from_numpy(X_val))
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    device = torch.device("cuda")
    model = TCNAutoencoder()
    model.to(device)

    train(model, train_loader, device, epochs=50)

    train_ch_err = score_windows(model, X_train, device, k=1)
    ch_scale = np.maximum(np.quantile(train_ch_err, 0.99, axis=0), 1e-6)

    train_scores = (train_ch_err / ch_scale).max(axis=1)
    threshold = float(np.quantile(train_scores, 0.99))

    val_ch_err = score_windows(model, X_val, device, k=1)
    val_scores = (val_ch_err / ch_scale).max(axis=1)
    results = evaluate_scores(val_scores, y_val, meta_val, threshold)

    print(f"\nChannel 99th-pct scales: {np.round(ch_scale, 4)}")
    print(f"Threshold (99th pct train): {threshold:.4f}")
    print(json.dumps(results, indent=2))

    torch.save(model.state_dict(), "training/tcn_ae.pt")
    Path("training/threshold.json").write_text(
        json.dumps(
            {
                "threshold": threshold,
                "ch_scale": ch_scale.tolist(),
                "window_size": 30,
                "score_k": 1,
            },
            indent=2,
        )
    )
