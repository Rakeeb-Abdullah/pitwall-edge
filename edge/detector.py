import json
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort


class TelemetryDetector:
    """Streaming 1D-TCN autoencoder anomaly detector for edge deployment."""

    def __init__(
        self,
        onnx_path: str | Path = "training/tcn_ae.onnx",
        scaler_path: str | Path = "training/scaler.json",
        threshold_path: str | Path = "training/threshold.json",
        intra_op_threads: int | None = None,
    ) -> None:
        scaler_cfg = json.loads(Path(scaler_path).read_text(encoding="utf-8"))
        thresh_cfg = json.loads(Path(threshold_path).read_text(encoding="utf-8"))

        self.feature_cols: list[str] = scaler_cfg.get("feature_cols")

        # Support both list and {col: val} dict formats in scaler.json
        raw_mean = scaler_cfg["mean"]
        raw_std = scaler_cfg["std"]
        self.mean = np.array(raw_mean, dtype=np.float32)
        self.std = np.array(raw_std, dtype=np.float32)

        self.threshold = float(thresh_cfg["threshold"])
        self.ch_scale = np.array(thresh_cfg["ch_scale"], dtype=np.float32)
        self.window_size = int(thresh_cfg.get("window_size", 30))
        self.score_k = int(thresh_cfg.get("score_k", 1))

        # Optional dual fast+EMA mode calibrated by training/calibrate.py
        self.mode = str(thresh_cfg.get("mode", "single"))
        self.smooth_k = int(thresh_cfg.get("smooth_k", 5))
        self.ch_scale_smooth = np.array(
            thresh_cfg.get("ch_scale_smooth", thresh_cfg["ch_scale"]), dtype=np.float32
        )
        self.ema_alpha = float(thresh_cfg.get("ema_alpha", 0.35))
        self.fast_threshold = float(thresh_cfg.get("fast_threshold", self.threshold))
        self.ema_threshold = float(thresh_cfg.get("ema_threshold", self.threshold))
        self.min_consec = int(thresh_cfg.get("min_consec", 1))

        sess_opts = ort.SessionOptions()
        if intra_op_threads is not None:
            sess_opts.intra_op_num_threads = intra_op_threads
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.sess = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.sess.get_inputs()[0].name
        self.buffer: deque[np.ndarray] = deque(maxlen=self.window_size)
        self.ema = np.zeros(len(self.feature_cols), dtype=np.float32)
        self.consec = 0

    def reset(self) -> None:
        self.buffer.clear()
        self.ema.fill(0.0)
        self.consec = 0

    def score_window(self, window: np.ndarray) -> dict[str, Any]:
        recon = self.sess.run(None, {self.input_name: window})[0]
        sq_err = (window - recon) ** 2
        fast_err = sq_err[0, -self.score_k :, :].mean(axis=0)

        if self.mode == "dual_ema":
            smooth_err = sq_err[0, -self.smooth_k :, :].mean(axis=0)
            fast_ratios = fast_err / self.ch_scale
            smooth_ratios = smooth_err / self.ch_scale_smooth
            self.ema = (
                self.ema_alpha * smooth_ratios + (1.0 - self.ema_alpha) * self.ema
            )

            fast_norm = fast_ratios / self.fast_threshold
            ema_norm = self.ema / self.ema_threshold
            ratios = np.maximum(fast_norm, ema_norm)
            top_idx = int(np.argmax(ratios))
            score = float(ratios[top_idx])

            if float(fast_norm.max()) >= 1.0:
                self.consec += 1
                is_anomaly = True
            elif float(ema_norm.max()) >= 1.0:
                self.consec += 1
                is_anomaly = self.consec >= self.min_consec
            else:
                self.consec = 0
                is_anomaly = False
        else:
            ratios = fast_err / self.ch_scale
            top_idx = int(np.argmax(ratios))
            score = float(ratios[top_idx])
            is_anomaly = bool(score >= self.threshold)

        return {
            "is_anomaly": bool(is_anomaly),
            "score": round(score, 4),
            "threshold": round(self.threshold, 4),
            "top_channel": self.feature_cols[top_idx],
            "channel_ratios": {
                col: round(float(r), 3) for col, r in zip(self.feature_cols, ratios)
            },
            "actual_scaled": round(float(window[0, -1, top_idx]), 4),
            "expected_scaled": round(float(recon[0, -1, top_idx]), 4),
        }

    def push(self, frame: dict[str, float]) -> dict[str, Any] | None:
        raw = np.array([frame[c] for c in self.feature_cols], dtype=np.float32)
        scaled = (raw - self.mean) / self.std
        self.buffer.append(scaled)

        if len(self.buffer) < self.window_size:
            return None

        window = np.stack(self.buffer, axis=0)[np.newaxis, :, :]
        return self.score_window(window)
