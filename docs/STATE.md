# PitWall-Edge State
- Current Phase: 5B -> 6 (Pi 5 ARM64 Deployment / LLM Fault Diagnostician)
- Hardware: Linux laptop (RTX 4060 8GB) + Raspberry Pi 5 (64-bit)
- Decisions: 10 Hz OpenF1 + physics brake-temp; 100 Hz synthetic stress mode; JSON scaler + per-channel 99th-pct error scaling (`k=1`, `max` aggregation, no sklearn/pickle on Pi); 99th-pct train threshold (`2.41`); MQTT; QLoRA in Phase 6.
- Completed:
  - Phase 1–4: Data pipeline, scaler/windows, 50-epoch 1D-TCN (`tcn_ae.onnx`), ONNX parity (`2.86e-06`), locked `test.parquet` benchmark (32/32 faults caught, PR-AUC 0.5538, Clean FP 0.0084).
  - Phase 5 (Local): Streaming ring-buffer detector (`edge/detector.py`), latency benchmark (`edge/benchmark.py`: 0.292 ms mean / 0.388 ms p99 on x86 CPU), MQTT watchdog (`edge/mqtt_node.py`) + scenario replayer (`edge/replay_pub.py`) verified end-to-end.