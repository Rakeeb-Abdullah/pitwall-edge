# PitWall-Edge State
- Current Phase: 2A (Ready to start Time-Series Preprocessing & Baseline)
- Hardware: Linux laptop (RTX 4060 8GB) + Raspberry Pi 5 (64-bit)
- Decisions: 10 Hz OpenF1 + physics brake-temp; 100 Hz synthetic stress mode; MQTT; QLoRA in Phase 6.
- Completed:
  - Phase 1: Repo scaffold, DVC, OpenF1 10 Hz ingestion, physics brake_temp_c, lap-level train/val/test splits + 4 fault injectors, pytest data contracts, Makefile.