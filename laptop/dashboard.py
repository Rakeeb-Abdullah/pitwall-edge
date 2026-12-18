import argparse
import json
import queue
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import paho.mqtt.client as mqtt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
for sub in ("edge", "training"):
    if str(REPO_ROOT / sub) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / sub))

from detector import TelemetryDetector
from metrics import evaluate_scores, summarize_latency
from stream_driver import TELEMETRY_COLS, build_scenarios

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


class DashboardState:
    def __init__(
        self,
        broker: str,
        port: int,
        telemetry_topic: str,
        alert_topic: str,
        parquet_path: str,
        diag_topic: str = "pitwall/diagnoses",
        pred_topic: str = "pitwall/predictions",
    ) -> None:
        self.broker = broker
        self.port = port
        self.telemetry_topic = telemetry_topic
        self.alert_topic = alert_topic
        self.diag_topic = diag_topic
        self.pred_topic = pred_topic
        self.parquet_path = parquet_path

        self.lock = threading.Lock()
        self.clients: set[queue.Queue[str]] = set()

        self.mqtt_connected = False
        self.mqtt_client: mqtt.Client | None = None

        self.sim_running = False
        self.sim_target = "mqtt"
        self.sim_stop_evt = threading.Event()
        self.sim_thread: threading.Thread | None = None

        self.recent_alerts: deque[dict[str, Any]] = deque(maxlen=60)
        self.recent_diagnoses: deque[dict[str, Any]] = deque(maxlen=40)
        self.scenarios: dict[str, dict[str, Any]] = {}
        self.scenario_order: list[str] = []
        self.run_records: list[dict[str, Any]] = []
        self.last_benchmark: dict[str, Any] | None = None
        self._gt_lookup: dict[tuple[str, float], tuple[int, str]] | None = None

    def add_client(self) -> queue.Queue[str]:
        q: queue.Queue[str] = queue.Queue(maxsize=256)
        with self.lock:
            self.clients.add(q)
        return q

    def remove_client(self, q: queue.Queue[str]) -> None:
        with self.lock:
            self.clients.discard(q)

    def broadcast(self, event_type: str, data: Any) -> None:
        payload = f"data: {json.dumps({'type': event_type, 'data': data})}\n\n"
        with self.lock:
            clients = list(self.clients)
        for q in clients:
            try:
                q.put_nowait(payload)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(payload)
                except queue.Empty:
                    pass

    def status_dict(self) -> dict[str, Any]:
        return {
            "mqtt_connected": self.mqtt_connected,
            "broker": self.broker,
            "port": self.port,
            "sim_running": self.sim_running,
            "sim_target": self.sim_target,
        }

    def scenarios_list(self) -> list[dict[str, Any]]:
        out = []
        for sid in self.scenario_order:
            s = self.scenarios[sid]
            infers = s["infer_ms_list"]
            out.append(
                {
                    "scenario_id": sid,
                    "driver_number": s["driver_number"],
                    "lap_number": s["lap_number"],
                    "frames": s["frames"],
                    "alerts": s["alerts"],
                    "peak_score": s["peak_score"],
                    "top_channel": s["top_channel"],
                    "mean_infer_ms": (sum(infers) / len(infers)) if infers else None,
                }
            )
        return out

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "status": self.status_dict(),
                "recent_alerts": list(self.recent_alerts),
                "recent_diagnoses": list(self.recent_diagnoses),
                "scenarios": self.scenarios_list(),
                "benchmark": self.last_benchmark,
            }

    def clear(self) -> None:
        with self.lock:
            self.recent_alerts.clear()
            self.recent_diagnoses.clear()
            self.scenarios.clear()
            self.scenario_order.clear()
            self.run_records.clear()
            self.last_benchmark = None
        self.broadcast("scenarios", [])
        self.broadcast("benchmark", None)

    def _ensure_scenario(
        self, sid: str, driver: Any = None, lap: Any = None
    ) -> dict[str, Any]:
        if sid not in self.scenarios:
            self.scenarios[sid] = {
                "driver_number": driver,
                "lap_number": lap,
                "frames": 0,
                "alerts": 0,
                "peak_score": 0.0,
                "top_channel": None,
                "infer_ms_list": [],
            }
            self.scenario_order.append(sid)
        elif driver is not None:
            self.scenarios[sid]["driver_number"] = driver
            self.scenarios[sid]["lap_number"] = lap
        return self.scenarios[sid]

    def record_telemetry(self, frame: dict[str, Any]) -> None:
        if frame.get("reset"):
            self.broadcast("reset", {})
            return

        sid = str(frame.get("scenario_id") or "live_stream")
        with self.lock:
            entry = self._ensure_scenario(
                sid, frame.get("driver_number"), frame.get("lap_number")
            )
            entry["frames"] += 1
            should_push_table = entry["frames"] == 1 or entry["frames"] % 25 == 0
            scenarios_snap = self.scenarios_list() if should_push_table else None

        self.broadcast("telemetry", frame)
        if scenarios_snap is not None:
            self.broadcast("scenarios", scenarios_snap)

    def record_alert(self, alert: dict[str, Any]) -> None:
        sid = str(alert.get("scenario_id") or "live_stream")
        score = float(alert.get("score") or 0.0)
        infer_ms = alert.get("infer_ms")
        with self.lock:
            self.recent_alerts.append(alert)
            entry = self._ensure_scenario(sid)
            entry["alerts"] += 1
            if score >= entry["peak_score"]:
                entry["peak_score"] = score
                entry["top_channel"] = alert.get("top_channel")
            if infer_ms is not None:
                entry["infer_ms_list"].append(float(infer_ms))
            scenarios_snap = self.scenarios_list()

        self.broadcast("alert", alert)
        self.broadcast("scenarios", scenarios_snap)

    def _get_gt_lookup(self) -> dict[tuple[str, float], tuple[int, str]]:
        if self._gt_lookup is None:
            gt_df = pd.read_parquet(
                self.parquet_path,
                columns=["scenario_id", "time_s", "is_anomaly", "fault_type"],
            )
            self._gt_lookup = {
                (str(sid), round(float(t), 3)): (int(y), str(ft))
                for sid, t, y, ft in zip(
                    gt_df["scenario_id"],
                    gt_df["time_s"],
                    gt_df["is_anomaly"],
                    gt_df["fault_type"],
                )
            }
        return self._gt_lookup

    def _append_run_record(self, pred: dict[str, Any]) -> None:
        sid = pred.get("scenario_id")
        t = pred.get("timestamp_s")
        score = pred.get("score")
        if sid is None or t is None or score is None:
            return
        with self.lock:
            self.run_records.append(
                {
                    "scenario_id": str(sid),
                    "time_s": float(t),
                    "score": float(score),
                    "threshold": float(pred.get("threshold", 1.0)),
                    "pred": 1 if pred.get("is_anomaly") else 0,
                    "infer_ms": (
                        float(pred["infer_ms"])
                        if pred.get("infer_ms") is not None
                        else None
                    ),
                }
            )

    def compute_benchmark(self) -> dict[str, Any] | None:
        with self.lock:
            records = list(self.run_records)
        if not records:
            return None

        gt = self._get_gt_lookup()
        scores, preds, y_true, meta_rows, latencies = [], [], [], [], []
        threshold = records[-1]["threshold"]

        for r in records:
            if r["infer_ms"] is not None:
                latencies.append(r["infer_ms"])
            key = (r["scenario_id"], round(r["time_s"], 3))
            if key not in gt:
                continue
            y, ftype = gt[key]
            scores.append(r["score"])
            preds.append(r["pred"])
            y_true.append(y)
            meta_rows.append(
                {
                    "scenario_id": r["scenario_id"],
                    "fault_type": ftype,
                    "time_s": r["time_s"],
                }
            )

        if not meta_rows:
            return None

        meta_df = pd.DataFrame(meta_rows)
        metrics = evaluate_scores(
            scores, y_true, meta_df, threshold=threshold, preds=preds
        )
        latency = summarize_latency(latencies)
        result = {
            "source": self.sim_target if self.sim_running else "live",
            "threshold": round(threshold, 4),
            "metrics": metrics,
            "latency": latency,
        }
        with self.lock:
            self.last_benchmark = result
        self.broadcast("benchmark", result)
        return result

    def build_report_data(self) -> dict[str, Any]:
        if self.last_benchmark is None and self.run_records:
            self.compute_benchmark()
        snap = self.snapshot()
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": snap["status"],
            "benchmark": snap["benchmark"],
            "scenarios": snap["scenarios"],
            "diagnoses": snap["recent_diagnoses"],
            "recent_alerts": snap["recent_alerts"],
        }

    def build_markdown_report(self) -> str:
        data = self.build_report_data()
        bench = data["benchmark"]
        lines = [
            "# PitWall-Edge Final Test Report",
            "",
            f"- **Generated (UTC):** {data['generated_at']}",
            f"- **Broker:** `{data['status']['broker']}:{data['status']['port']}`",
            "",
        ]

        if bench and bench.get("metrics"):
            m = bench["metrics"]
            lines += [
                "## 1. Accuracy Benchmark (`metrics.py`)",
                "",
                "| Metric | Value |",
                "| :--- | :--- |",
                f"| Windows Graded | `{m['windows']}` |",
                f"| Threshold | `{bench['threshold']}` |",
                f"| PR-AUC | `{m['pr_auc'] if m['pr_auc'] is not None else 'N/A'}` |",
                f"| F1 Score | `{m['f1']}` |",
                f"| Precision | `{m['precision'] * 100:.1f}%` (TP={m['tp']}, FP={m['fp']}) |",
                f"| Recall | `{m['recall'] * 100:.1f}%` (TP={m['tp']}, FN={m['fn']}) |",
                f"| Clean-Lap FP Rate | `{m['clean_fp_rate'] * 100:.2f}%` |",
                "",
            ]
            if m.get("per_fault"):
                lines += [
                    "### Per-Fault Detection & Time-to-Detect (TTD)",
                    "",
                    "| Fault Type | Detected | Mean TTD (s) |",
                    "| :--- | :---: | :---: |",
                ]
                for ftype, info in m["per_fault"].items():
                    ttd = f"{info['mean_ttd_s']:.2f}s" if info["mean_ttd_s"] is not None else "N/A"
                    lines.append(f"| `{ftype}` | {info['detected']} | {ttd} |")
                lines.append("")

            lat = bench.get("latency")
            if lat:
                lines += [
                    "## 2. Edge Inference Latency",
                    "",
                    "| Metric | Value |",
                    "| :--- | :--- |",
                    f"| Scored Frames | `{lat['count']}` |",
                    f"| Mean | `{lat['mean_ms']:.3f} ms` (`{lat['max_hz']:.1f} Hz` max) |",
                    f"| p50 / p95 / p99 | `{lat['p50_ms']:.3f} ms` / `{lat['p95_ms']:.3f} ms` / `{lat['p99_ms']:.3f} ms` |",
                    f"| 10 Hz Real-Time (< 100 ms) | `{'PASS' if lat['ok_10hz'] else 'FAIL'}` |",
                    f"| 100 Hz Stress (< 10 ms) | `{'PASS' if lat['ok_100hz'] else 'FAIL'}` |",
                    "",
                ]
        else:
            lines += ["## 1. Benchmark", "", "_No scored predictions recorded yet._", ""]

        scenarios = data["scenarios"]
        if scenarios:
            lines += [
                "## 3. Scenario Scorecard",
                "",
                "| Scenario ID | Driver / Lap | Frames | Alerts | Peak Score | Top Channel | Mean Infer |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            for s in scenarios:
                inf = f"{s['mean_infer_ms']:.2f} ms" if s["mean_infer_ms"] is not None else "—"
                pk = f"{s['peak_score']:.2f}" if s["peak_score"] else "—"
                lines.append(
                    f"| `{s['scenario_id']}` | #{s['driver_number']} / L{s['lap_number']} | "
                    f"{s['frames']} | {s['alerts']} | {pk} | `{s['top_channel'] or '—'}` | {inf} |"
                )
            lines.append("")

        diags = data["diagnoses"]
        if diags:
            lines += ["## 4. LLM Pit-Wall Diagnoses", ""]
            for rec in diags:
                d = rec.get("diagnosis", {})
                tag = "FAULT" if d.get("is_true_fault") else "TRANSIENT"
                lines += [
                    f"- **[{tag}] `{d.get('diagnosis', 'unknown')}`** (`{d.get('confidence', '—')}`) — "
                    f"`{rec.get('scenario_id')}` @ `t={rec.get('timestamp_s')}s` "
                    f"(sensor: `{d.get('affected_sensor', '—')}`, LLM: `{rec.get('llm_ms', '—')} ms`)",
                    f"  - **Summary:** {d.get('summary', '—')}",
                    f"  - **Action:** {d.get('recommended_action', '—')}",
                ]
            lines.append("")

        return "\n".join(lines)

    def record_prediction(self, pred: dict[str, Any]) -> None:
        self._append_run_record(pred)
        self.broadcast("prediction", pred)

    def record_diagnosis(self, record: dict[str, Any]) -> None:
        with self.lock:
            self.recent_diagnoses.append(record)
        self.broadcast("diagnosis", record)

    def start_mqtt(self) -> None:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

        def on_connect(c, userdata, flags, reason_code, properties):
            if reason_code == 0:
                self.mqtt_connected = True
                topics = [(self.telemetry_topic, 0), (self.alert_topic, 0)]
                if self.pred_topic:
                    topics.append((self.pred_topic, 0))
                if self.diag_topic:
                    topics.append((self.diag_topic, 0))
                c.subscribe(topics)
                print(
                    f"[DASHBOARD] MQTT connected to {self.broker}:{self.port} "
                    f"(sub: {self.telemetry_topic}, {self.pred_topic}, {self.alert_topic}, {self.diag_topic})"
                )
            else:
                self.mqtt_connected = False
            self.broadcast("status", self.status_dict())

        def on_disconnect(c, userdata, disconnect_flags, reason_code, properties):
            self.mqtt_connected = False
            self.broadcast("status", self.status_dict())

        def on_message(c, userdata, msg):
            try:
                payload = json.loads(msg.payload.decode("utf-8"))
            except json.JSONDecodeError:
                return
            if msg.topic == self.telemetry_topic:
                self.record_telemetry(payload)
            elif msg.topic == self.pred_topic:
                self.record_prediction(payload)
            elif msg.topic == self.alert_topic:
                self.record_alert(payload)
            elif msg.topic == self.diag_topic:
                self.record_diagnosis(payload)

        client.on_connect = on_connect
        client.on_disconnect = on_disconnect
        client.on_message = on_message
        self.mqtt_client = client

        try:
            client.connect_async(self.broker, self.port, keepalive=60)
            client.loop_start()
        except Exception as exc:
            print(f"[DASHBOARD] MQTT unavailable ({exc}); Local ONNX Demo still ready.")

    def start_simulation(
        self, hz: float = 25.0, target: str = "mqtt"
    ) -> tuple[bool, str]:
        with self.lock:
            if self.sim_running:
                return False, "Simulation already running."
            if target == "mqtt" and not self.mqtt_connected:
                return (
                    False,
                    f"MQTT broker ({self.broker}:{self.port}) is not connected. "
                    "Switch to 'Local ONNX Demo' or start your Pi MQTT broker.",
                )
            self.sim_running = True
            self.sim_target = target
            self.sim_stop_evt.clear()

        self.broadcast("status", self.status_dict())

        def runner() -> None:
            try:
                df = pd.read_parquet(self.parquet_path)
                stint = build_scenarios(df, mode="stint")
                detector = (
                    TelemetryDetector(intra_op_threads=1) if target == "local" else None
                )
                period = 1.0 / max(hz, 1.0)

                for spec in stint:
                    if self.sim_stop_evt.is_set():
                        break

                    if target == "mqtt" and self.mqtt_client is not None:
                        self.mqtt_client.publish(
                            self.telemetry_topic, json.dumps({"reset": True})
                        )
                    else:
                        assert detector is not None
                        detector.reset()
                        self.record_telemetry({"reset": True})

                    payload_cols = [c for c in TELEMETRY_COLS if c in spec.df.columns]
                    for row in spec.df[payload_cols].to_dict(orient="records"):
                        if self.sim_stop_evt.is_set():
                            break
                        t0 = time.perf_counter()

                        if target == "mqtt" and self.mqtt_client is not None:
                            self.mqtt_client.publish(
                                self.telemetry_topic, json.dumps(row)
                            )
                        else:
                            assert detector is not None
                            ti0 = time.perf_counter()
                            result = detector.push(row)
                            infer_ms = (time.perf_counter() - ti0) * 1000.0
                            enriched = dict(row)
                            if result is not None:
                                enriched["_is_anomaly"] = result["is_anomaly"]
                                enriched["_score"] = result["score"]
                                enriched["_threshold"] = result["threshold"]
                                enriched["_top_channel"] = result["top_channel"]
                                enriched["_channel_ratios"] = result["channel_ratios"]
                                enriched["_actual_scaled"] = result["actual_scaled"]
                                enriched["_expected_scaled"] = result["expected_scaled"]
                                self._append_run_record(
                                    {
                                        "scenario_id": row.get("scenario_id"),
                                        "timestamp_s": row.get("time_s"),
                                        "infer_ms": round(infer_ms, 3),
                                        **result,
                                    }
                                )
                            self.record_telemetry(enriched)

                            if result is not None and result["is_anomaly"]:
                                self.record_alert(
                                    {
                                        "timestamp_s": row.get("time_s"),
                                        "scenario_id": row.get("scenario_id"),
                                        "infer_ms": round(infer_ms, 3),
                                        **result,
                                    }
                                )

                        sleep_s = period - (time.perf_counter() - t0)
                        if sleep_s > 0:
                            time.sleep(sleep_s)

                    if not self.sim_stop_evt.is_set():
                        time.sleep(0.4)
            finally:
                if target == "mqtt":
                    # Wait briefly for final in-flight Pi predictions to arrive
                    time.sleep(0.6)
                with self.lock:
                    self.sim_running = False
                self.compute_benchmark()
                self.broadcast("status", self.status_dict())
                self.broadcast("scenarios", self.scenarios_list())

        self.sim_thread = threading.Thread(target=runner, daemon=True)
        self.sim_thread.start()
        return True, "Started"

    def stop_simulation(self) -> None:
        self.sim_stop_evt.set()


def make_handler(state: DashboardState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = STATIC_INDEX.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/state":
                self._send_json(200, state.snapshot())
                return

            if parsed.path == "/api/report":
                qs = parse_qs(parsed.query)
                fmt = qs.get("format", ["md"])[0].lower()
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                if fmt == "json":
                    body = json.dumps(state.build_report_data(), indent=2).encode("utf-8")
                    ctype = "application/json; charset=utf-8"
                    fname = f"pitwall_report_{ts}.json"
                else:
                    body = state.build_markdown_report().encode("utf-8")
                    ctype = "text/markdown; charset=utf-8"
                    fname = f"pitwall_report_{ts}.md"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header(
                    "Content-Disposition", f'attachment; filename="{fname}"'
                )
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()

                q = state.add_client()
                try:
                    # Initial status push
                    init_msg = f"data: {json.dumps({'type': 'status', 'data': state.status_dict()})}\n\n"
                    self.wfile.write(init_msg.encode("utf-8"))
                    self.wfile.flush()

                    while True:
                        try:
                            msg = q.get(timeout=15.0)
                            self.wfile.write(msg.encode("utf-8"))
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    state.remove_client(q)
                return

            self.send_error(404, "Not Found")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(body.decode("utf-8"))
            except json.JSONDecodeError:
                data = {}

            if self.path == "/api/sim/start":
                ok, msg = state.start_simulation(
                    hz=float(data.get("hz", 25.0)),
                    target=str(data.get("target", "mqtt")),
                )
                self._send_json(
                    200 if ok else 400, {"ok": ok, "error": None if ok else msg}
                )
                return

            if self.path == "/api/sim/stop":
                state.stop_simulation()
                self._send_json(200, {"ok": True})
                return

            if self.path == "/api/clear":
                state.clear()
                self._send_json(200, {"ok": True})
                return

            if self.path == "/api/benchmark":
                bench = state.compute_benchmark()
                self._send_json(200, {"ok": bench is not None, "benchmark": bench})
                return

            self.send_error(404, "Not Found")

    return Handler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PitWall-Edge live telemetry & Pi anomaly web dashboard."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--broker", default="localhost", help="Pi/MQTT broker host.")
    parser.add_argument("--mqtt-port", type=int, default=1883)
    parser.add_argument("--telemetry-topic", default="pitwall/telemetry")
    parser.add_argument("--pred-topic", default="pitwall/predictions")
    parser.add_argument("--alert-topic", default="pitwall/alerts")
    parser.add_argument("--diag-topic", default="pitwall/diagnoses")
    parser.add_argument("--parquet", default="data/faults/test.parquet")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    state = DashboardState(
        broker=args.broker,
        port=args.mqtt_port,
        telemetry_topic=args.telemetry_topic,
        alert_topic=args.alert_topic,
        parquet_path=args.parquet,
        diag_topic=args.diag_topic,
        pred_topic=args.pred_topic,
    )
    state.start_mqtt()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"[DASHBOARD] PitWall-Edge UI running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[DASHBOARD] Shutting down...")
    finally:
        state.stop_simulation()
        if state.mqtt_client is not None:
            state.mqtt_client.loop_stop()
            state.mqtt_client.disconnect()
        server.server_close()


if __name__ == "__main__":
    main()
