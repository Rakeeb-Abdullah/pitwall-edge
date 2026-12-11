import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from model import TCNAutoencoder
from preprocess import create_windows, load_scaler, transform_df
from torch.utils.data import DataLoader, TensorDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate reconstruction and normalized-error plots for validation samples."
    )
    parser.add_argument(
        "--show", action="store_true", help="Display plots interactively."
    )
    parser.add_argument("--batch-size", type=int, default=512)
    return parser.parse_args()


def reconstruct_windows(
    model: torch.nn.Module,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X)),
        batch_size=batch_size,
        shuffle=False,
    )
    recons: list[np.ndarray] = []
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            recons.append(model(xb).cpu().numpy())
    return np.concatenate(recons, axis=0)


def main() -> None:
    args = parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    thresh_cfg = json.loads(Path("training/threshold.json").read_text(encoding="utf-8"))
    threshold = float(thresh_cfg["threshold"])
    ch_scale = np.array(thresh_cfg["ch_scale"], dtype=np.float32)
    window_size = int(thresh_cfg.get("window_size", 30))
    score_k = int(thresh_cfg.get("score_k", 1))

    val_df = pd.read_parquet("data/faults/val.parquet")
    scaler = load_scaler("training/scaler.json")
    val_scaled = transform_df(val_df, scaler)

    X_val, y_val, meta_val = create_windows(
        val_scaled, window_size=window_size, stride=1
    )

    model = TCNAutoencoder(
        in_features=X_val.shape[-1],
        window_size=window_size,
        latent_dim=16,
    ).to(device)
    model.load_state_dict(
        torch.load("training/tcn_ae.pt", map_location=device, weights_only=True)
    )
    model.eval()

    x_hat = reconstruct_windows(model, X_val, device, batch_size=args.batch_size)

    per_step_err = (X_val - x_hat) ** 2  # (N, W, C)
    latest_err = per_step_err[:, -score_k:, :].mean(axis=1)  # (N, C)
    ratios = latest_err / ch_scale  # (N, C)
    scores = ratios.max(axis=1)  # (N,)
    preds = (scores >= threshold).astype(int)

    channels = (
        scaler.get("feature_cols")
        or scaler.get("columns")
        or [f"ch_{i}" for i in range(X_val.shape[-1])]
    )

    samples: list[tuple[str, int]] = []
    clean_idxs = np.where((y_val == 0) & (preds == 0))[0]
    if len(clean_idxs) > 0:
        samples.append(("clean_normal", int(clean_idxs[0])))

    if "fault_type" in meta_val.columns:
        for ftype in sorted(meta_val["fault_type"].dropna().unique()):
            mask = (meta_val["fault_type"] == ftype) & (y_val == 1)
            idxs = np.where(mask)[0]
            if len(idxs) > 0:
                best = int(idxs[np.argmax(scores[idxs])])
                samples.append((str(ftype), best))

    out_dir = Path("reports/vis")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_axis = np.arange(-(window_size - 1), 1) * 0.1

    for label, idx in samples:
        top_ch = int(np.argmax(ratios[idx]))
        ch_name = channels[top_ch]

        fig, (ax1, ax2) = plt.subplots(
            2,
            1,
            figsize=(8.5, 5.5),
            sharex=True,
            gridspec_kw={"height_ratios": [1.3, 1]},
        )
        ax1.plot(t_axis, X_val[idx, :, top_ch], label="Actual X (scaled)", linewidth=2)
        ax1.plot(
            t_axis,
            x_hat[idx, :, top_ch],
            label="Reconstructed X_hat",
            linewidth=2,
            linestyle="--",
        )
        ax1.set_ylabel("Scaled Value")
        ax1.set_title(
            f"{label} | top={ch_name} | score={scores[idx]:.2f} "
            f"(thresh={threshold:.2f}) | pred={preds[idx]} / y={y_val[idx]}"
        )
        ax1.legend(loc="best")
        ax1.grid(True, alpha=0.3)

        ax2.plot(
            t_axis,
            per_step_err[idx, :, top_ch] / ch_scale[top_ch],
            label=f"{ch_name} normalized error",
            linewidth=2,
        )
        ax2.axhline(
            threshold,
            color="red",
            linestyle=":",
            linewidth=1.5,
            label=f"Threshold ({threshold:.2f})",
        )
        ax2.set_xlabel("Relative Time (s)")
        ax2.set_ylabel("Normalized Err")
        ax2.legend(loc="best")
        ax2.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(out_dir / f"{label}_idx{idx}.png", dpi=150)
        if args.show:
            plt.show()
        plt.close(fig)

    print(f"Saved {len(samples)} plots to {out_dir}")


if __name__ == "__main__":
    main()
