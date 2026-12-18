# PitWall-Edge

**Real-time F1 telemetry anomaly detection on Raspberry Pi 5 + local LLM fault diagnosis & Pit-Wall Command Center.**

PitWall-Edge splits real-time motorsport telemetry monitoring into two latency tiers:
1. **Edge Tier (Raspberry Pi 5, CPU ONNX Runtime):** A lightweight 1D-TCN autoencoder (`training/tcn_ae.onnx`) processes 30-frame (`3.0 s` @ `10 Hz`) windows across 6 channels in **< 0.5 ms/frame** using a dual fast/smooth-EMA detector (`dual_ema`), flagging both instant sensor glitches and gradual thermal drifts.
2. **Pit-Wall Tier (Laptop RTX 4060 + Ollama):** `laptop/llm_node.py` subscribes to gated Pi alerts over MQTT, queries a local LLM (`qwen2.5:3b`, JSON mode) to classify the physical fault mode vs normal driving transients, and streams live telemetry, predictions, LLM diagnoses, and post-run benchmarks to a zero-dependency web dashboard (`laptop/dashboard.py`).

---

## Architecture

```
stream_driver.py (or Dashboard "Start Stint")
   ──▶ MQTT: pitwall/telemetry
       ▼
Raspberry Pi 5 — edge/mqtt_node.py ──▶ edge/detector.py (tcn_ae.onnx + dual_ema)
   ├──▶ MQTT: pitwall/predictions (every scored frame)
   └──▶ MQTT: pitwall/alerts (gated anomalies)
       ▼
Laptop (RTX 4060) — laptop/llm_node.py + Ollama (qwen2.5:3b)
   └──▶ MQTT: pitwall/diagnoses (+ data/diagnostics/alerts_log.jsonl)
       ▼
Laptop — laptop/dashboard.py (:8080) ──▶ SSE (/events) ──▶ Pit-Wall Web UI
```

### Monitored Channels (10 Hz)
`speed` (km/h) · `rpm` · `throttle` (%) · `n_gear` (1–8) · `brake` (0/100) · `brake_temp_c` (°C, physics-synthesized)

---

## Held-Out Test Benchmark (`data/faults/test.parquet`, 37,635 windows)

Calibrated strictly on clean validation laps (`training/calibrate.py`, `dual_ema` mode):

| Metric | Result |
| :--- | :---: |
| **Event Detection** | **`32/32` (`100%`)** |
| **PR-AUC** | **`0.6069`** |
| **F1 Score (raw / gated)** | **`0.7112` / `0.7038`** |
| **Precision / Recall** | **`69.1%` / `71.7%`** |
| **Clean-Lap FP Rate** | **`0.76%`** (`0` FPs on curated stint clean lap) |
| **ONNX Latency (x86 CPU)** | **`0.36 ms` mean / `0.49 ms` p99** (`10 Hz` & `100 Hz` PASS) |

### Per-Fault Detection & Mean Time-to-Detect (TTD)

| Fault Type | Detected | Mean TTD |
| :--- | :---: | :---: |
| `sensor_spike` | `8/8` | `0.00 s` |
| `sensor_dropout` | `8/8` | `0.00 s` |
| `stuck_sensor` | `8/8` | `0.92 s` |
| `brake_drift` | `8/8` | `3.88 s` |

---

## Quickstart

### Setup
```bash
# Laptop (training, LLM node, dashboard)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Raspberry Pi 5 (lightweight edge runtime only)
pip install -r requirements-pi.txt
```

### Live Demo (Raspberry Pi + Laptop)
1. **On the Raspberry Pi** (with Mosquitto running on port `1883`):
   ```bash
   python edge/mqtt_node.py --broker localhost
   ```
2. **Laptop — LLM Diagnostician** (with `ollama serve` + `qwen2.5:3b` pulled):
   ```bash
   python laptop/llm_node.py --broker <PI_IP> --backend ollama --model qwen2.5:3b
   ```
3. **Laptop — Pit-Wall Web Dashboard:**
   ```bash
   python laptop/dashboard.py --broker <PI_IP> --port 8080
   ```
   Open **`http://127.0.0.1:8080`** and click **Start Stint** (or run `python edge/stream_driver.py --broker <PI_IP> --hz 25`).
4. **Download Final Report:** Click **Download Report** in the dashboard header (`.md` or `.json`) to export accuracy metrics, latency percentiles, scenario scorecard, and LLM diagnoses.

### Single-Machine Local Demo (One Command)
With Mosquitto running locally on `localhost:1883`:
```bash
make demo-local                  # uses Ollama qwen2.5:3b
LLM_BACKEND=mock make demo-local # instant zero-GPU mode
```

---

## Useful `Makefile` Commands

| Command | Description |
| :--- | :--- |
| `make data` | Synthesize physics brake temps & build train/val/test splits |
| `make train` | Train 1D-TCN autoencoder (`training/tcn_ae.pt`) |
| `make calibrate` | Calibrate `dual_ema` thresholds on clean val laps (`training/threshold.json`) |
| `make eval` | Evaluate on held-out `data/faults/test.parquet` |
| `make bench` | Benchmark ONNX single-window latency (`p50`/`p95`/`p99`) |
| `make dashboard` | Start Pit-Wall Web UI on `http://127.0.0.1:8080` |
| `make demo-local` | Launch `mqtt_node.py` + `llm_node.py` + `dashboard.py` together |
| `make test` | Run `pytest` suite |
| `make lint` | Run `ruff check` and `ruff format --check` |

---

## Repository Layout

```
├── data/           # OpenF1 ingestion, physics brake-temp model, fault splits
├── training/       # 1D-TCN autoencoder, dual_ema calibration, ONNX export, metrics
├── edge/           # Pi 5 ONNX detector, MQTT watchdog, stint simulator, benchmark
├── laptop/         # Ollama LLM diagnostician, SFT dataset builder, Web Dashboard
├── scripts/        # One-command local demo launcher
├── tests/          # Pytest test suite
└── docs/STATE.md   # Project phase log & hardware decisions
```
