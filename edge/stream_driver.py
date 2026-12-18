import argparse
import json
import random
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import paho.mqtt.client as mqtt
import pandas as pd

TELEMETRY_COLS = [
    "time_s",
    "speed",
    "rpm",
    "throttle",
    "n_gear",
    "brake",
    "brake_temp_c",
    "driver_number",
    "lap_number",
    "scenario_id",
]

STINT_ORDER = [
    "normal",
    "sensor_spike",
    "sensor_dropout",
    "stuck_sensor",
    "brake_drift",
]


@dataclass
class ScenarioSpec:
    scenario_id: str
    fault_type: str
    driver_number: int
    lap_number: int
    df: pd.DataFrame
    fault_start_s: float | None = None
    fault_end_s: float | None = None

    @property
    def is_faulty(self) -> bool:
        return self.fault_start_s is not None


@dataclass
class ScenarioResult:
    scenario_id: str
    fault_type: str
    is_faulty: bool
    detected: bool = False
    ttd_s: float | None = None
    tp_alerts: int = 0
    fp_alerts: int = 0
    infer_ms_list: list[float] = field(default_factory=list)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Simulate a real race telemetry test case over MQTT, streaming to the "
            "Pi detector (mqtt_node.py) and grading its live alerts."
        )
    )
    parser.add_argument("--parquet", default="data/faults/test.parquet")
    parser.add_argument("--driver", type=int, default=None, help="e.g. 1 or 44")
    parser.add_argument(
        "--mode",
        choices=["stint", "all"],
        default="stint",
        help="'stint' runs 1 clean lap + 1 of each fault type; 'all' runs every scenario.",
    )
    parser.add_argument(
        "--fault-type",
        default=None,
        help="Filter to a specific fault type (e.g. brake_drift, sensor_spike, normal).",
    )
    parser.add_argument(
        "--scenario",
        default=None,
        help="Run a single scenario_id (e.g. drv1_lap10_brake_drift).",
    )
    parser.add_argument("--max-scenarios", type=int, default=None)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hz", type=float, default=10.0)
    parser.add_argument(
        "--broker", default="localhost", help="Pi/MQTT broker IP or host."
    )
    parser.add_argument("--port", type=int, default=1883)
    parser.add_argument("--topic", default="pitwall/telemetry")
    parser.add_argument("--alert-topic", default="pitwall/alerts")
    parser.add_argument(
        "--settle-s",
        type=float,
        default=0.5,
        help="Seconds to wait after a scenario ends for in-flight Pi alerts.",
    )
    parser.add_argument("--loop", action="store_true", help="Loop until Ctrl+C.")
    return parser.parse_args()


def build_scenarios(
    df: pd.DataFrame,
    mode: str = "stint",
    driver: int | None = None,
    fault_type: str | None = None,
    scenario_id: str | None = None,
    max_scenarios: int | None = None,
    shuffle: bool = False,
    seed: int = 42,
) -> list[ScenarioSpec]:
    if driver is not None:
        df = df[df["driver_number"] == driver]
    if scenario_id is not None:
        df = df[df["scenario_id"] == scenario_id]
    if df.empty:
        raise ValueError(f"No rows found for driver={driver}, scenario={scenario_id!r}")

    specs: list[ScenarioSpec] = []
    for sid, grp in df.groupby("scenario_id", sort=False):
        scen_df = grp.sort_values("time_s").reset_index(drop=True)
        fault_rows = scen_df[scen_df["is_anomaly"] == 1]
        if fault_rows.empty:
            ftype = "normal"
            f_start = None
            f_end = None
        else:
            ftype = str(fault_rows["fault_type"].iloc[0])
            f_start = float(fault_rows["time_s"].iloc[0])
            f_end = float(fault_rows["time_s"].iloc[-1])

        specs.append(
            ScenarioSpec(
                scenario_id=str(sid),
                fault_type=ftype,
                driver_number=int(scen_df["driver_number"].iloc[0]),
                lap_number=int(scen_df["lap_number"].iloc[0]),
                df=scen_df,
                fault_start_s=f_start,
                fault_end_s=f_end,
            )
        )

    if fault_type is not None:
        specs = [s for s in specs if s.fault_type == fault_type]
        if not specs:
            raise ValueError(f"No scenarios found for fault_type={fault_type!r}")
    elif scenario_id is None and mode == "stint":
        # Curate a realistic multi-lap stint: 1 clean baseline lap + 1 of each fault type,
        # preferring distinct (driver, lap) pairs when available.
        selected: list[ScenarioSpec] = []
        used_laps: set[tuple[int, int]] = set()
        for ftype in STINT_ORDER:
            candidates = [s for s in specs if s.fault_type == ftype]
            if not candidates:
                continue
            fresh = [
                s
                for s in candidates
                if (s.driver_number, s.lap_number) not in used_laps
            ]
            chosen = fresh[0] if fresh else candidates[0]
            selected.append(chosen)
            used_laps.add((chosen.driver_number, chosen.lap_number))
        specs = selected

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(specs)

    if max_scenarios is not None:
        specs = specs[:max_scenarios]

    return specs


def evaluate_scenario(
    spec: ScenarioSpec, alerts: list[dict[str, Any]]
) -> ScenarioResult:
    res = ScenarioResult(
        scenario_id=spec.scenario_id,
        fault_type=spec.fault_type,
        is_faulty=spec.is_faulty,
    )
    first_tp_t: float | None = None

    for alert in alerts:
        t = alert.get("timestamp_s")
        infer_ms = alert.get("infer_ms")
        if infer_ms is not None:
            res.infer_ms_list.append(float(infer_ms))

        if (
            spec.is_faulty
            and t is not None
            and spec.fault_start_s is not None
            and spec.fault_end_s is not None
            and spec.fault_start_s <= float(t) <= spec.fault_end_s
        ):
            res.tp_alerts += 1
            if first_tp_t is None or float(t) < first_tp_t:
                first_tp_t = float(t)
        else:
            res.fp_alerts += 1

    if spec.is_faulty and first_tp_t is not None and spec.fault_start_s is not None:
        res.detected = True
        res.ttd_s = round(first_tp_t - spec.fault_start_s, 2)

    return res


def print_scorecard(results: list[ScenarioResult]) -> None:
    if not results:
        return

    faulty = [r for r in results if r.is_faulty]
    clean = [r for r in results if not r.is_faulty]
    all_infer = [ms for r in results for ms in r.infer_ms_list]

    print("\n" + "=" * 68)
    print("PITWALL-EDGE LIVE TEST SCORECARD")
    print("=" * 68)
    print(f"Scenarios completed : {len(results)}")
    if faulty:
        det = sum(1 for r in faulty if r.detected)
        print(f"Fault detection     : {det}/{len(faulty)}")
        by_type: dict[str, list[ScenarioResult]] = defaultdict(list)
        for r in faulty:
            by_type[r.fault_type].append(r)
        for ftype, items in sorted(by_type.items()):
            hits = [r.ttd_s for r in items if r.detected and r.ttd_s is not None]
            ttd_str = f"{np.mean(hits):.2f}s" if hits else "N/A"
            print(
                f"  - {ftype:<16}: {len(hits)}/{len(items)} detected | mean TTD={ttd_str}"
            )
    if clean:
        clean_fps = sum(r.fp_alerts for r in clean)
        clean_ok = sum(1 for r in clean if r.fp_alerts == 0)
        print(
            f"Clean laps          : {clean_ok}/{len(clean)} alert-free | "
            f"total FP alerts={clean_fps}"
        )
    if all_infer:
        print(
            f"Pi inference latency: mean={np.mean(all_infer):.2f} ms | "
            f"p95={np.percentile(all_infer, 95):.2f} ms"
        )
    print("=" * 68)


def main() -> None:
    args = parse_args()
    df = pd.read_parquet(args.parquet)
    scenarios = build_scenarios(
        df,
        mode=args.mode,
        driver=args.driver,
        fault_type=args.fault_type,
        scenario_id=args.scenario,
        max_scenarios=args.max_scenarios,
        shuffle=args.shuffle,
        seed=args.seed,
    )

    print(
        f"[SIM] Loaded {len(scenarios)} scenario(s) ({args.mode} mode) @ {args.hz} Hz | "
        f"broker={args.broker}:{args.port}"
    )

    lock = threading.Lock()
    connected_evt = threading.Event()
    subscribed_evt = threading.Event()
    active_spec: list[ScenarioSpec | None] = [None]
    scenario_alerts: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def on_connect(client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            connected_evt.set()
            client.subscribe(args.alert_topic)
        else:
            print(f"[SIM] MQTT connect failed: {reason_code}")

    def on_subscribe(client, userdata, mid, reason_code_list, properties):
        subscribed_evt.set()

    def on_message(client, userdata, msg):
        try:
            alert = json.loads(msg.payload.decode("utf-8"))
        except json.JSONDecodeError:
            return

        with lock:
            spec = active_spec[0]
            sid = alert.get("scenario_id") or (spec.scenario_id if spec else "unknown")
            scenario_alerts[sid].append(alert)

        t = alert.get("timestamp_s")
        top = alert.get("top_channel")
        score = alert.get("score")
        thresh = alert.get("threshold")
        infer_ms = alert.get("infer_ms")

        tag = "ALERT"
        if spec is not None and sid == spec.scenario_id and t is not None:
            if (
                spec.is_faulty
                and spec.fault_start_s is not None
                and spec.fault_end_s is not None
                and spec.fault_start_s <= float(t) <= spec.fault_end_s
            ):
                tag = "TP"
            else:
                tag = "FP"

        print(
            f"  [PI {tag}] t={t}s | top={top} | "
            f"score={score}/{thresh} | infer={infer_ms} ms"
        )

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)  # type: ignore
    client.on_connect = on_connect
    client.on_subscribe = on_subscribe
    client.on_message = on_message
    client.connect(args.broker, args.port, keepalive=60)
    client.loop_start()

    if not connected_evt.wait(timeout=5.0):
        client.loop_stop()
        client.disconnect()
        raise TimeoutError(
            f"Timed out connecting to MQTT broker at {args.broker}:{args.port}"
        )
    subscribed_evt.wait(timeout=2.0)
    print(
        f"[SIM] Connected. Publishing -> {args.topic} | Listening <- {args.alert_topic}"
    )

    period = 1.0 / args.hz
    pass_num = 0
    completed_results: list[ScenarioResult] = []

    try:
        while True:
            pass_num += 1
            for spec in scenarios:
                with lock:
                    active_spec[0] = spec
                    scenario_alerts[spec.scenario_id].clear()

                client.publish(args.topic, json.dumps({"reset": True}))
                fault_info = (
                    f" (hidden fault: {spec.fault_type} @ t={spec.fault_start_s:.1f}s..{spec.fault_end_s:.1f}s)"
                    if spec.is_faulty
                    else " (clean lap)"
                )
                print(
                    f"\n[PASS #{pass_num}] {spec.scenario_id} | "
                    f"drv={spec.driver_number} lap={spec.lap_number} | "
                    f"{len(spec.df)} frames{fault_info}"
                )

                # Strip ground-truth columns before publishing to the Pi.
                payload_cols = [c for c in TELEMETRY_COLS if c in spec.df.columns]
                for row in spec.df[payload_cols].to_dict(orient="records"):
                    t0 = time.perf_counter()
                    client.publish(args.topic, json.dumps(row))
                    sleep_s = period - (time.perf_counter() - t0)
                    if sleep_s > 0:
                        time.sleep(sleep_s)

                if args.settle_s > 0:
                    time.sleep(args.settle_s)

                with lock:
                    alerts = list(scenario_alerts[spec.scenario_id])
                    active_spec[0] = None

                res = evaluate_scenario(spec, alerts)
                completed_results.append(res)

                if res.is_faulty:
                    status = (
                        f"DETECTED (TTD={res.ttd_s:.2f}s, TP={res.tp_alerts}, FP={res.fp_alerts})"
                        if res.detected
                        else f"MISSED (FP={res.fp_alerts})"
                    )
                else:
                    status = (
                        "CLEAN (0 alerts)"
                        if res.fp_alerts == 0
                        else f"FALSE POSITIVE ({res.fp_alerts} alerts)"
                    )
                print(f"[RESULT] {spec.scenario_id} -> {status}")

            if not args.loop:
                break
    except KeyboardInterrupt:
        print("\n[SIM] Stopped by user.")
    finally:
        print_scorecard(completed_results)
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
