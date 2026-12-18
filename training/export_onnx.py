import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from metrics import evaluate_scores
from model import TCNAutoencoder
from preprocess import create_windows, load_scaler, transform_df


def export_model(
    pt_path: Path,
    onnx_path: Path,
    window_size: int = 30,
    in_features: int = 6,
    latent_dim: int = 16,
) -> None:
    model = TCNAutoencoder(
        in_features=in_features,
        window_size=window_size,
        latent_dim=latent_dim,
    ).to(torch.device("cpu"))
    model.load_state_dict(torch.load(pt_path, weights_only=True, map_location="cpu"))
    model.eval()

    dummy_data = torch.randn(1, window_size, in_features, dtype=torch.float32)
    batch_dim = torch.export.Dim("batch")
    onnx_program = torch.onnx.export(
        model,
        (dummy_data,),
        dynamo=True,
        input_names=["input"],
        output_names=["recon"],
        dynamic_shapes={"x": {0: batch_dim}},
    )
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_program.save(str(onnx_path))  # type: ignore


def verify_parity(
    pt_path: Path,
    onnx_path: Path,
    window_size: int = 30,
    in_features: int = 6,
    latent_dim: int = 16,
    atol: float = 1e-5,
) -> float:
    model = TCNAutoencoder(
        in_features=in_features,
        window_size=window_size,
        latent_dim=latent_dim,
    ).to(torch.device("cpu"))
    model.load_state_dict(torch.load(pt_path, weights_only=True, map_location="cpu"))
    model.eval()

    sample_x = np.random.default_rng(42).standard_normal(
        (4, window_size, in_features), dtype=np.float32
    )
    with torch.no_grad():
        pt_out = model(torch.from_numpy(sample_x)).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    onnx_out = sess.run(None, {input_name: sample_x})[0]

    max_diff = float(np.max(np.abs(pt_out - onnx_out)))
    assert np.allclose(pt_out, onnx_out, atol=atol), (  # type: ignore
        f"Parity failed: max_diff={max_diff:.2e} > atol={atol:.2e}"
    )
    return max_diff


def predict_onnx(
    sess: ort.InferenceSession,
    X: np.ndarray,
    batch_size: int = 512,
) -> np.ndarray:
    input_name = sess.get_inputs()[0].name
    recons: list[np.ndarray] = []

    for start in range(0, len(X), batch_size):
        xb = np.asarray(X[start : start + batch_size], dtype=np.float32)
        recon_b = sess.run(None, {input_name: xb})[0]
        recons.append(recon_b)  # type: ignore

    return np.concatenate(recons, axis=0)


def main() -> None:
    pt_path = Path("training/tcn_ae.pt")
    onnx_path = Path("training/tcn_ae.onnx")

    scaler = load_scaler("training/scaler.json")
    thresh_cfg = json.loads(Path("training/threshold.json").read_text(encoding="utf-8"))

    threshold = float(thresh_cfg["threshold"])
    ch_scale = np.array(thresh_cfg["ch_scale"], dtype=np.float32)
    window_size = int(thresh_cfg.get("window_size", 30))
    score_k = int(thresh_cfg.get("score_k", 1))
    in_features = len(ch_scale)

    export_model(
        pt_path=pt_path,
        onnx_path=onnx_path,
        window_size=window_size,
        in_features=in_features,
        latent_dim=16,
    )
    max_diff = verify_parity(
        pt_path=pt_path,
        onnx_path=onnx_path,
        window_size=window_size,
        in_features=in_features,
        latent_dim=16,
    )
    print(f"ONNX parity verified | max_abs_diff: {max_diff:.2e}")

    test_df = pd.read_parquet("data/faults/test.parquet")
    test_scaled = transform_df(test_df, scaler)
    X_test, y_test, meta_test = create_windows(
        test_scaled, window_size=window_size, stride=1
    )

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    recon_test = predict_onnx(sess, X_test, batch_size=512)

    ch_err = ((X_test - recon_test) ** 2)[:, -score_k:, :].mean(axis=1)
    test_scores = (ch_err / ch_scale).max(axis=1)
    results = evaluate_scores(test_scores, y_test, meta_test, threshold)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
