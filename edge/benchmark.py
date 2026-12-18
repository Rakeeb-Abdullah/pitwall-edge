import argparse
import sys
import time
from pathlib import Path

import numpy as np
from detector import TelemetryDetector

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "training") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "training"))

from metrics import summarize_latency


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

    stats = summarize_latency(latencies_ms)
    assert stats is not None

    print(f"Iterations : {args.iters} (warmup={args.warmup}, threads={args.threads})")
    print(f"Mean       : {stats['mean_ms']:.3f} ms ({stats['max_hz']:.1f} Hz max)")
    print(f"p50        : {stats['p50_ms']:.3f} ms")
    print(f"p95        : {stats['p95_ms']:.3f} ms")
    print(f"p99        : {stats['p99_ms']:.3f} ms")
    print(f"10 Hz OK?  : {'YES' if stats['ok_10hz'] else 'NO'} (< 100 ms)")
    print(f"100 Hz OK? : {'YES' if stats['ok_100hz'] else 'NO'} (< 10 ms)")


if __name__ == "__main__":
    main()
