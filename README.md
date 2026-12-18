# PitWall-Edge

**An AI "co-engineer" for Formula 1 race cars — catching sensor failures and overheating brakes in less than a millisecond on a Raspberry Pi, then explaining what went wrong in plain English on a live Pit-Wall dashboard.**

---

## What Is PitWall-Edge? (In Plain English)

During a Formula 1 race, a car streams hundreds of sensor readings every second — **speed, engine RPM, throttle, gear, brake pressure, and brake temperature**. If a brake starts overheating or a speed sensor suddenly glitches, race engineers have only seconds to react before a crash or retirement.

**PitWall-Edge** recreates a real F1 pit-wall monitoring system using two everyday computers:

1. **The "On-Car" Watchdog (Raspberry Pi 5):**
   - Watches 6 live car sensors 10 times per second using real 2024 Bahrain Grand Prix telemetry.
   - Instead of hard-coded rules, a compact AI model learned what **normal racing looks like** from clean laps.
   - Every fraction of a second, it compares what the car *actually* did against what it *expected* a healthy car to do. If something looks abnormal (a sudden spike, a dead sensor, a frozen reading, or overheating brakes), it raises an alert in **under 0.5 milliseconds**.

2. **The "Pit-Wall" AI Race Engineer (Laptop + Local LLM + Live Dashboard):**
   - Whenever the Raspberry Pi raises an alert, a local AI assistant (`qwen2.5:3b` running privately on the laptop GPU — no cloud or internet needed) reads the alert and writes a **plain-English diagnosis and recommended action** (for example: *"Brake temperature is drifting abnormally high — adjust brake bias and manage cooling"*), while filtering out harmless one-frame braking blips.
   - Everything appears live on a dark-mode **Pit-Wall Web Dashboard** (`http://127.0.0.1:8080`) with real-time sensor charts, anomaly graphs, live AI diagnoses, and a one-click downloadable test report.

---

## Live Pit-Wall Command Center

### Real-Time Telemetry, Anomaly Score, Predictions & LLM Diagnostician
![PitWall-Edge Live Dashboard](docs/assets/dashboard_live.png)

### Post-Run Scenario & Benchmark Scorecard (`metrics.py`)
![PitWall-Edge Post-Run Benchmark Scorecard](docs/assets/dashboard_benchmark.png)

---

## Visual Examples: How the AI Spots Faults

In each plot below:
- **Solid blue line (top):** Actual telemetry coming off the car.
- **Dashed orange line (top):** What the AI model expected a healthy car to do.
- **Blue error curve vs Red dotted line (bottom):** When the gap between actual and expected crosses the red threshold, an alarm fires.

| Instant Sensor Spike | Sudden Sensor Dropout |
| :---: | :---: |
| ![Sensor Spike Detection](docs/assets/fault_sensor_spike.png) | ![Sensor Dropout Detection](docs/assets/fault_sensor_dropout.png) |
| *Single-frame unphysical spike caught instantly (`0.00 s` delay).* | *Sensor suddenly drops out while the rest of the car runs normally (`0.00 s` delay).* |

| Stuck / Frozen Sensor | Gradual Brake Overheating (`brake_drift`) |
| :---: | :---: |
| ![Stuck Sensor Detection](docs/assets/fault_stuck_sensor.png) | ![Brake Drift Detection](docs/assets/fault_brake_drift.png) |
| *Sensor freezes while speed/RPM keep changing (`0.92 s` mean delay).* | *Slow thermal drift caught early by the smoothed EMA branch (`3.88 s` mean delay).* |

---

## Technical Architecture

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
└── docs/           # Architecture state log (STATE.md) & README assets
```
