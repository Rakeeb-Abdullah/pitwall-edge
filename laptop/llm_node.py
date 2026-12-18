import argparse
import json
import time
import urllib.error
import urllib.request
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import paho.mqtt.client as mqtt

BASE_INSTRUCTIONS = """You are an F1 Pit-Wall Telemetry Fault Diagnostician.
You receive real-time anomaly alerts from a 1D-TCN autoencoder running at 10 Hz on an edge node.

Monitored channels (standardized z-scores; dual_ema normalized score where threshold = 1.0):
- speed (km/h), rpm, throttle (%), n_gear (1-8), brake (0 or 100), brake_temp_c (deg C)
- Note: score is already normalized by the channel/branch threshold, so score = 1.0 is the limit, 1.5 = 1.5x limit, 5.0 = 5x limit.

Classification rules:
1. driving_transient (is_true_fault=false): Short (1-3 frame) blip isolated to brake or n_gear during heavy braking/downshift zones, or minor single-channel blips with score < 2.5 and normal correlated channels.
2. sensor_spike (is_true_fault=true): Sudden extreme jump (trigger="fast_spike", typically score >= 3.0 on speed, rpm, or throttle) uncorrelated with other channels.
3. sensor_dropout (is_true_fault=true): Channel drops abruptly toward zero/negative z-score (actual_scaled sharply lower than expected_scaled) while correlated powertrain channels remain active.
4. stuck_sensor (is_true_fault=true): Channel freezes at a constant value over multiple consecutive frames (trigger="persistent", consec_frames >= 3) while speed/throttle/gear change around it.
5. brake_drift (is_true_fault=true): Persistent upward creep on brake_temp_c over consecutive frames (actual_scaled > expected_scaled) exceeding expected braking heat load.

Respond ONLY with valid JSON matching this exact schema:
{
  "is_true_fault": true or false,
  "diagnosis": "sensor_spike | sensor_dropout | stuck_sensor | brake_drift | driving_transient | unknown",
  "affected_sensor": "channel name",
  "confidence": "low | medium | high",
  "summary": "One concise sentence explaining what happened physically.",
  "recommended_action": "Short pit-wall engineering action."
}"""

FEW_SHOT_EXAMPLES = """

Examples:

Input: {"current_alert": {"trigger": "fast_spike", "consec_frames": 1, "score": 1.45, "threshold": 1.0, "top_channel": "brake", "channel_ratios": {"speed": 0.18, "rpm": 0.12, "throttle": 0.10, "n_gear": 0.45, "brake": 1.45, "brake_temp_c": 0.08}, "actual_scaled": 1.85, "expected_scaled": -0.42}}
Output: {"is_true_fault": false, "diagnosis": "driving_transient", "affected_sensor": "brake", "confidence": "high", "summary": "Isolated 1-frame step transient on brake during heavy corner-entry braking with nominal correlated channels.", "recommended_action": "No action required; normal braking zone step transient."}

Input: {"current_alert": {"trigger": "fast_spike", "consec_frames": 2, "score": 8.40, "threshold": 1.0, "top_channel": "speed", "channel_ratios": {"speed": 8.40, "rpm": 0.35, "throttle": 0.22, "n_gear": 0.15, "brake": 0.09, "brake_temp_c": 0.11}, "actual_scaled": 4.92, "expected_scaled": 0.41}}
Output: {"is_true_fault": true, "diagnosis": "sensor_spike", "affected_sensor": "speed", "confidence": "high", "summary": "Abrupt unphysical spike on speed (score 8.4x limit) while rpm and gear remain steady.", "recommended_action": "Filter single-sample spike and verify primary wheel-speed harness on next pit window."}

Input: {"current_alert": {"trigger": "fast_spike", "consec_frames": 3, "score": 5.90, "threshold": 1.0, "top_channel": "rpm", "channel_ratios": {"speed": 0.42, "rpm": 5.90, "throttle": 0.31, "n_gear": 0.19, "brake": 0.08, "brake_temp_c": 0.12}, "actual_scaled": -3.65, "expected_scaled": 0.78}}
Output: {"is_true_fault": true, "diagnosis": "sensor_dropout", "affected_sensor": "rpm", "confidence": "high", "summary": "Sudden signal dropout on rpm (actual=-3.65 vs expected=0.78) while vehicle speed remains high.", "recommended_action": "Switch telemetry feed to backup engine-speed channel and inspect wiring loom."}

Input: {"current_alert": {"trigger": "persistent", "consec_frames": 5, "score": 2.35, "threshold": 1.0, "top_channel": "throttle", "channel_ratios": {"speed": 0.55, "rpm": 0.48, "throttle": 2.35, "n_gear": 0.32, "brake": 0.14, "brake_temp_c": 0.10}, "actual_scaled": 0.62, "expected_scaled": -0.94}}
Output: {"is_true_fault": true, "diagnosis": "stuck_sensor", "affected_sensor": "throttle", "confidence": "high", "summary": "Throttle sensor frozen at constant value over 5 consecutive frames while speed and rpm decelerate.", "recommended_action": "Flag frozen throttle channel as invalid and cross-check pedal position backup."}

Input: {"current_alert": {"trigger": "persistent", "consec_frames": 6, "score": 2.85, "threshold": 1.0, "top_channel": "brake_temp_c", "channel_ratios": {"speed": 0.16, "rpm": 0.11, "throttle": 0.12, "n_gear": 0.09, "brake": 0.21, "brake_temp_c": 2.85}, "actual_scaled": 2.74, "expected_scaled": 0.51}}
Output: {"is_true_fault": true, "diagnosis": "brake_drift", "affected_sensor": "brake_temp_c", "confidence": "high", "summary": "Sustained upward thermal drift on brake_temp_c over 6 consecutive frames exceeding expected braking heat load.", "recommended_action": "Instruct driver to manage brake bias and cooling; inspect caliper temperatures."}"""

SYSTEM_PROMPT = BASE_INSTRUCTIONS + FEW_SHOT_EXAMPLES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PitWall-Edge LLM Fault Diagnostician."
    )
    parser.add_argument(
        "--broker", default="localhost", help="MQTT broker host (Pi IP)."
    )
    parser.add_argument("--port", type=int, default=1883)
    parser.add_argument("--sub-topic", default="pitwall/alerts")
    parser.add_argument("--pub-topic", default="pitwall/diagnoses")
    parser.add_argument("--backend", choices=["ollama", "mock"], default="ollama")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--ollama-url", default="http://localhost:11434/api/chat")
    parser.add_argument("--diag-cooldown", type=float, default=2.5)
    parser.add_argument("--log-path", default="data/diagnostics/alerts_log.jsonl")
    return parser.parse_args()


def build_user_prompt(
    alert: dict[str, Any], recent_alerts: list[dict[str, Any]]
) -> str:
    payload = {
        "current_alert": {
            "timestamp_s": alert.get("timestamp_s"),
            "scenario_id": alert.get("scenario_id"),
            "trigger": alert.get("trigger"),
            "consec_frames": alert.get("consec_frames"),
            "score": alert.get("score"),
            "threshold": alert.get("threshold"),
            "top_channel": alert.get("top_channel"),
            "channel_ratios": alert.get("channel_ratios"),
            "actual_scaled": alert.get("actual_scaled"),
            "expected_scaled": alert.get("expected_scaled"),
        },
        "recent_scenario_alerts": [
            {
                "timestamp_s": a.get("timestamp_s"),
                "top_channel": a.get("top_channel"),
                "score": a.get("score"),
                "consec_frames": a.get("consec_frames"),
            }
            for a in recent_alerts[-4:]
        ],
    }
    return f"Diagnose this telemetry alert:\n{json.dumps(payload, indent=2)}"


def query_ollama(
    user_prompt: str,
    model: str = "qwen2.5:3b",
    url: str = "http://localhost:11434/api/chat",
    system_prompt: str = SYSTEM_PROMPT,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    body = {
        "model": model,
        "stream": False,
        "format": "json",
        "keep_alive": "15m",
        "options": {"temperature": 0.0, "num_predict": 220},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    return json.loads(raw["message"]["content"])


def query_mock(alert: dict[str, Any]) -> dict[str, Any]:
    top = alert.get("top_channel", "unknown")
    score = float(alert.get("score", 0.0))
    thresh = float(alert.get("threshold", 1.0) or 1.0)
    norm_score = score / thresh
    consec = int(alert.get("consec_frames", 1))
    actual = float(alert.get("actual_scaled", 0.0) or 0.0)
    expected = float(alert.get("expected_scaled", 0.0) or 0.0)

    if top in {"brake", "n_gear"} and consec <= 3 and norm_score < 2.5:
        return {
            "is_true_fault": False,
            "diagnosis": "driving_transient",
            "affected_sensor": top,
            "confidence": "high",
            "summary": f"Short {consec}-frame step transient on {top} ({norm_score:.1f}x limit) during braking/downshift.",
            "recommended_action": "No action required; normal braking zone transient.",
        }
    if top == "brake_temp_c":
        return {
            "is_true_fault": True,
            "diagnosis": "brake_drift",
            "affected_sensor": top,
            "confidence": "high",
            "summary": f"Sustained thermal deviation on brake_temp_c ({norm_score:.1f}x limit over {consec} frames).",
            "recommended_action": "Check brake cooling ducts and bias; monitor caliper temps.",
        }
    if actual < -2.0 and expected > -0.5:
        return {
            "is_true_fault": True,
            "diagnosis": "sensor_dropout",
            "affected_sensor": top,
            "confidence": "high",
            "summary": f"Abrupt dropout on {top} (actual={actual:.2f} vs expected={expected:.2f}).",
            "recommended_action": f"Switch {top} telemetry feed to backup channel and inspect wiring loom.",
        }
    is_spike = norm_score >= 3.0 and consec <= 3
    return {
        "is_true_fault": True,
        "diagnosis": "sensor_spike" if is_spike else "stuck_sensor",
        "affected_sensor": top,
        "confidence": "high" if norm_score >= 3.0 else "medium",
        "summary": f"Anomalous deviation on {top} ({norm_score:.1f}x limit, actual={actual:.2f} vs expected={expected:.2f}).",
        "recommended_action": f"Inspect {top} sensor feed and switch to redundant channel if persistent.",
    }


def main() -> None:
    args = parse_args()
    log_file = Path(args.log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    if args.backend == "ollama":
        print(f"[DIAGNOSTICIAN] Warming up {args.model} in Ollama...")
        try:
            query_ollama(
                'Return {"status": "ready"}',
                model=args.model,
                url=args.ollama_url,
                timeout_s=45.0,
            )
            print("[DIAGNOSTICIAN] Model warm and pinned in VRAM.")
        except Exception as exc:  # noqa: BLE001
            print(f"[DIAGNOSTICIAN][WARN] Warmup failed ({exc}); mock fallback active.")

    history: dict[str, deque[dict[str, Any]]] = defaultdict(lambda: deque(maxlen=6))
    last_diag_ts: dict[str, float] = {}

    def on_connect(client, userdata, flags, reason_code, properties):
        print(
            f"[DIAGNOSTICIAN] Connected ({reason_code}) -> subscribing to {args.sub_topic} "
            f"(backend={args.backend}, model={args.model})"
        )
        client.subscribe(args.sub_topic)

    def on_message(client, userdata, msg):
        alert = json.loads(msg.payload.decode("utf-8"))
        sid = str(alert.get("scenario_id") or "live_session")
        history[sid].append(alert)

        now = time.time()
        if (now - last_diag_ts.get(sid, 0.0)) < args.diag_cooldown:
            return

        t0 = time.perf_counter()
        try:
            if args.backend == "mock":
                diagnosis = query_mock(alert)
            else:
                prompt = build_user_prompt(alert, list(history[sid]))
                diagnosis = query_ollama(prompt, model=args.model, url=args.ollama_url)
        except (
            urllib.error.URLError,
            TimeoutError,
            json.JSONDecodeError,
            KeyError,
        ) as exc:
            print(
                f"[DIAGNOSTICIAN][WARN] LLM call failed ({exc}); falling back to mock."
            )
            diagnosis = query_mock(alert)
        llm_ms = (time.perf_counter() - t0) * 1000.0
        last_diag_ts[sid] = time.time()

        record = {
            "timestamp_s": alert.get("timestamp_s"),
            "scenario_id": sid,
            "llm_ms": round(llm_ms, 1),
            "alert": alert,
            "diagnosis": diagnosis,
        }
        with log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        client.publish(args.pub_topic, json.dumps(record))

        tag = "FAULT" if diagnosis.get("is_true_fault") else "TRANSIENT"
        print(
            f"\n[{tag}] {sid} @ t={alert.get('timestamp_s')}s | "
            f"{diagnosis.get('diagnosis')} ({diagnosis.get('confidence')}) | {llm_ms:.0f} ms\n"
            f"  Summary : {diagnosis.get('summary')}\n"
            f"  Action  : {diagnosis.get('recommended_action')}"
        )

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)  # type: ignore
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(args.broker, args.port, keepalive=60)

    try:
        client.loop_forever()
    except KeyboardInterrupt:
        print(f"\n[DIAGNOSTICIAN] Stopped. Logged diagnoses to {log_file}")


if __name__ == "__main__":
    main()
