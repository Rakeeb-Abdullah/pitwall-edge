from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def load_config(path: str = "data/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _init_scenario(lap_df: pd.DataFrame, scenario_id: str) -> pd.DataFrame:
    lap = lap_df.reset_index(drop=True).copy()
    lap["is_anomaly"] = 0
    lap["fault_type"] = "normal"
    lap["scenario_id"] = scenario_id
    return lap


def inject_brake_drift(
    lap_df: pd.DataFrame, start_idx: int, duration: int = 250, ramp_deg: float = 150.0
) -> pd.DataFrame:
    """Slow linear overheating ramp on brake_temp_c (killer demo fault)."""
    lap = lap_df.copy()
    end_idx = min(start_idx + duration, len(lap))
    actual_len = end_idx - start_idx
    lap.loc[start_idx : end_idx - 1, "brake_temp_c"] += np.linspace(
        0.0, ramp_deg, actual_len
    )
    lap.loc[start_idx : end_idx - 1, "is_anomaly"] = 1
    lap.loc[start_idx : end_idx - 1, "fault_type"] = "brake_drift"
    return lap


def inject_sensor_spike(
    lap_df: pd.DataFrame, start_idx: int, duration: int = 3, spike_kmh: float = 80.0
) -> pd.DataFrame:
    """Brief high-amplitude spike on speed."""
    lap = lap_df.copy()
    end_idx = min(start_idx + duration, len(lap))
    lap.loc[start_idx : end_idx - 1, "speed"] += spike_kmh
    lap.loc[start_idx : end_idx - 1, "is_anomaly"] = 1
    lap.loc[start_idx : end_idx - 1, "fault_type"] = "sensor_spike"
    return lap


def inject_sensor_dropout(
    lap_df: pd.DataFrame, start_idx: int, duration: int = 30
) -> pd.DataFrame:
    """RPM signal drops to zero for 3 seconds."""
    lap = lap_df.copy()
    end_idx = min(start_idx + duration, len(lap))
    lap.loc[start_idx : end_idx - 1, "rpm"] = 0.0
    lap.loc[start_idx : end_idx - 1, "is_anomaly"] = 1
    lap.loc[start_idx : end_idx - 1, "fault_type"] = "sensor_dropout"
    return lap


def inject_stuck_sensor(
    lap_df: pd.DataFrame, start_idx: int, duration: int = 60
) -> pd.DataFrame:
    """Brake temperature freezes at a constant reading for 6 seconds."""
    lap = lap_df.copy()
    end_idx = min(start_idx + duration, len(lap))
    stuck_val = lap.loc[start_idx, "brake_temp_c"]
    lap.loc[start_idx : end_idx - 1, "brake_temp_c"] = stuck_val
    lap.loc[start_idx : end_idx - 1, "is_anomaly"] = 1
    lap.loc[start_idx : end_idx - 1, "fault_type"] = "stuck_sensor"
    return lap


FAULT_INJECTORS: dict[str, Callable[[pd.DataFrame, int], pd.DataFrame]] = {
    "brake_drift": inject_brake_drift,
    "sensor_spike": inject_sensor_spike,
    "sensor_dropout": inject_sensor_dropout,
    "stuck_sensor": inject_stuck_sensor,
}


def build_eval_split(
    df: pd.DataFrame,
    lap_keys: list[tuple[int, int]],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Create 1 normal copy + 4 faulty copies per lap."""
    scenarios: list[pd.DataFrame] = []
    grouped = df.groupby(["driver_number", "lap_number"])

    for drv, lap_num in lap_keys:
        lap_df = grouped.get_group((drv, lap_num))
        base_id = f"drv{drv}_lap{lap_num}"

        # 1. Clean normal copy
        scenarios.append(_init_scenario(lap_df, f"{base_id}_normal"))

        # 2. One copy per fault type, injected safely away from lap edges
        low = min(200, len(lap_df) // 4)
        high = max(low + 1, len(lap_df) - 300)

        for fault_name, injector_fn in FAULT_INJECTORS.items():
            start_idx = int(rng.integers(low, high))
            base = _init_scenario(lap_df, f"{base_id}_{fault_name}")
            scenarios.append(injector_fn(base, start_idx))

    return pd.concat(scenarios, ignore_index=True)


def main() -> None:
    cfg = load_config()
    df = pd.read_parquet(cfg["output"]["with_brakes_parquet"])

    lap_keys = list(df.groupby(["driver_number", "lap_number"]).groups.keys())
    rng = np.random.default_rng(cfg["splits"]["seed"])
    rng.shuffle(lap_keys)

    n_total = len(lap_keys)
    n_train = int(n_total * cfg["splits"]["train_ratio"])
    n_val = int(n_total * cfg["splits"]["val_ratio"])

    train_keys = lap_keys[:n_train]
    val_keys = lap_keys[n_train : n_train + n_val]
    test_keys = lap_keys[n_train + n_val :]

    # Build clean train split
    grouped = df.groupby(["driver_number", "lap_number"])
    train_laps = [
        _init_scenario(grouped.get_group(k), f"drv{k[0]}_lap{k[1]}_normal")
        for k in train_keys
    ]
    train_df = pd.concat(train_laps, ignore_index=True)

    # Build labelled val & test splits
    val_df = build_eval_split(df, val_keys, rng)
    test_df = build_eval_split(df, test_keys, rng)

    for key, out_df in [
        ("train_parquet", train_df),
        ("val_parquet", val_df),
        ("test_parquet", test_df),
    ]:
        out_path = Path(cfg["output"][key])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_parquet(out_path, index=False)
        print(
            f"Saved {key}: {len(out_df):,} rows, "
            f"{out_df['scenario_id'].nunique()} scenarios -> {out_path}"
        )


if __name__ == "__main__":
    main()
