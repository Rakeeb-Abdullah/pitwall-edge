import argparse
import json
import time

import paho.mqtt.client as mqtt
from detector import TelemetryDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PitWall-Edge MQTT anomaly watchdog.")
    parser.add_argument("--broker", default="localhost")
    parser.add_argument("--port", type=int, default=1883)
    parser.add_argument("--sub-topic", default="pitwall/telemetry")
    parser.add_argument("--pub-topic", default="pitwall/alerts")
    parser.add_argument("--pred-topic", default="pitwall/predictions")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--cooldown",
        type=float,
        default=0.0,
        help="Minimum seconds between published alerts (0 = publish every hit).",
    )
    parser.add_argument(
        "--min-consec",
        type=int,
        default=3,
        help="Consecutive anomalous frames required before alerting.",
    )
    parser.add_argument(
        "--fast-score",
        type=float,
        default=10.0,
        help="Immediate alert threshold (bypasses --min-consec for spikes/dropouts).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    detector = TelemetryDetector(intra_op_threads=args.threads)
    state = {"last_alert_ts": 0.0, "frames": 0, "alerts": 0, "consec": 0}

    def on_connect(client, userdata, flags, reason_code, properties):
        print(f"[MQTT] Connected ({reason_code}) -> subscribing to {args.sub_topic}")
        client.subscribe(args.sub_topic)

    def on_message(client, userdata, msg):
        frame = json.loads(msg.payload.decode("utf-8"))
        if frame.get("reset"):
            detector.reset()
            state["consec"] = 0
            print("[DETECTOR] Buffer reset.")
            return

        t0 = time.perf_counter()
        result = detector.push(frame)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        state["frames"] += 1

        if result is None:
            state["consec"] = 0
            return

        if args.pred_topic:
            pred_payload = {
                "timestamp_s": frame.get("time_s"),
                "scenario_id": frame.get("scenario_id"),
                "infer_ms": round(infer_ms, 3),
                **result,
            }
            client.publish(args.pred_topic, json.dumps(pred_payload))

        if not result["is_anomaly"]:
            state["consec"] = 0
            return

        state["consec"] += 1
        if detector.mode == "dual_ema":
            # detector.py already applies fast_threshold + min_consec gating
            is_fast = detector.consec == 1
        else:
            is_fast = result["score"] >= args.fast_score
            is_persistent = state["consec"] >= args.min_consec
            if not (is_fast or is_persistent):
                return

        now = time.time()
        if (now - state["last_alert_ts"]) < args.cooldown:
            return

        state["last_alert_ts"] = now
        state["alerts"] += 1

        alert = {
            "timestamp_s": frame.get("time_s"),
            "scenario_id": frame.get("scenario_id"),
            "infer_ms": round(infer_ms, 3),
            "trigger": "fast_spike" if is_fast else "persistent",
            "consec_frames": state["consec"],
            **result,
        }
        client.publish(args.pub_topic, json.dumps(alert))
        print(
            f"[ALERT #{state['alerts']}] t={alert['timestamp_s']}s | "
            f"top={alert['top_channel']} | score={alert['score']} | "
            f"trigger={alert['trigger']} ({alert['infer_ms']} ms)"
        )

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(args.broker, args.port, keepalive=60)

    try:
        client.loop_forever()
    except KeyboardInterrupt:
        print(
            f"\n[MQTT] Stopped. Frames: {state['frames']} | Alerts: {state['alerts']}"
        )


if __name__ == "__main__":
    main()
