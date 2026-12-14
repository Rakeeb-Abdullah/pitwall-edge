import argparse
import time

import numpy as np
from detector import TelemetryDetector


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark single-window ONNX latency."
    )
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()

    detector = TelemetryDetector(intra_op_threads=args.threads)
    rng = np.random.default_rng(42)
    dummy_window = rng.standard_normal(
        (1, detector.window_size, len(detector.feature_cols)), dtype=np.float32
    )

    # Warmup
    for _ in range(args.warmup):
        detector.score_window(dummy_window)

    # Timed loop
    latencies_ms = np.empty(args.iters, dtype=np.float64)
    for i in range(args.iters):
        t0 = time.perf_counter()
        detector.score_window(dummy_window)
        latencies_ms[i] = (time.perf_counter() - t0) * 1000.0

    p50, p95, p99 = np.percentile(latencies_ms, [50, 95, 99])
    mean_ms = float(latencies_ms.mean())
    max_hz = 1000.0 / mean_ms

    print(f"Iterations : {args.iters} (warmup={args.warmup}, threads={args.threads})")
    print(f"Mean       : {mean_ms:.3f} ms ({max_hz:.1f} Hz max)")
    print(f"p50        : {p50:.3f} ms")
    print(f"p95        : {p95:.3f} ms")
    print(f"p99        : {p99:.3f} ms")
    print(f"10 Hz OK?  : {'YES' if p99 < 100.0 else 'NO'} (< 100 ms)")
    print(f"100 Hz OK? : {'YES' if p99 < 10.0 else 'NO'} (< 10 ms)")


if __name__ == "__main__":
    main()
