# PitWall-Edge State
- Current Phase: 3A (1D-TCN Autoencoder Architecture in PyTorch)
- Hardware: Linux laptop (RTX 4060 8GB) + Raspberry Pi 5 (64-bit)
- Decisions: 10 Hz OpenF1 + physics brake-temp; 100 Hz synthetic stress mode; JSON scaler (no sklearn/pickle on Pi); MQTT; QLoRA in Phase 6.
- Completed:
  - Phase 1: Repo scaffold, DVC, OpenF1 10 Hz ingestion, physics brake_temp_c, lap-level train/val/test splits + 4 fault injectors, pytest data contracts, Makefile.
  - Phase 2: Leak-free JSON scaler (`training/scaler.json`), 30-step sliding windows `(N, 30, 6)`, shared evaluator (`training/metrics.py`), Z-score baseline (`training/baseline.py`).
- Baseline Benchmark (val.parquet, Z-score @ 99.5th pct train = 2.929):
  - PR-AUC: 0.2064 | F1: 0.1970 | Clean FP Rate: 0.0067
  - Per-fault: sensor_dropout 6/6 (0.0s TTD), brake_drift 2/6 (17.05s TTD), sensor_spike 0/6, stuck_sensor 0/6