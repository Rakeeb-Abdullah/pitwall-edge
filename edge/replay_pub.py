import argparse
import json
import time

import paho.mqtt.client as mqtt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay a test.parquet scenario over MQTT."
    )
    parser.add_argument("--parquet", default="data/faults/test.parquet")
    parser.add_argument("--fault-type", default="sensor_spike")
    parser.add_argument("--hz", type=float, default=10.0)
    parser.add_argument("--broker", default="localhost")
    parser.add_argument("--port", type=int, default=1883)
    parser.add_argument("--topic", default="pitwall/telemetry")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_parquet(args.parquet)
    matches = df[df["fault_type"] == args.fault_type]
    if matches.empty:
        raise ValueError(f"No rows found for fault_type={args.fault_type!r}")

    scenario_id = matches["scenario_id"].iloc[0]
    scen_df = df[df["scenario_id"] == scenario_id].reset_index(drop=True)
    print(
        f"[REPLAY] Streaming scenario={scenario_id} ({len(scen_df)} frames @ {args.hz} Hz)"
    )

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.connect(args.broker, args.port, keepalive=60)
    client.loop_start()

    # Reset detector buffer before starting a fresh scenario
    client.publish(args.topic, json.dumps({"reset": True}))
    period = 1.0 / args.hz

    for row in scen_df.to_dict(orient="records"):
        t0 = time.perf_counter()
        client.publish(args.topic, json.dumps(row))
        sleep_s = period - (time.perf_counter() - t0)
        if sleep_s > 0:
            time.sleep(sleep_s)

    client.loop_stop()
    client.disconnect()
    print("[REPLAY] Done.")


if __name__ == "__main__":
    main()
