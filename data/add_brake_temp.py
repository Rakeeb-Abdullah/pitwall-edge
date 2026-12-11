import numpy as np
import pandas as pd
from fetch_laps import load_config


def add_temp_data(cfg_brake, lap_df: pd.DataFrame, dt):
    temps = np.empty(len(lap_df), dtype=np.float64)
    temps[0] = cfg_brake["t_init"]

    speed = lap_df["speed"].to_numpy()
    brake = lap_df["brake"].to_numpy()
    k_h = cfg_brake["k_heat"]
    k_c = cfg_brake["k_cool"]
    alpha = cfg_brake["alpha_airflow"]
    t_amb = cfg_brake["t_amb"]

    for i in range(1, len(lap_df)):
        temps[i] = temps[i - 1] + dt * (
            k_h * brake[i] * speed[i]
            - k_c * (temps[i - 1] - t_amb) * (1 + alpha * speed[i])
        )
        temps[i] = np.clip(temps[i], t_amb, 1100.0)
    rng = np.random.default_rng(cfg_brake["seed"])
    temps = temps + rng.normal(0.0, cfg_brake["noise_std"], size=len(temps))
    return temps


if __name__ == "__main__":
    cfg = load_config()
    df = pd.read_parquet(cfg["output"]["processed_parquet"])
    df_w_temp = pd.DataFrame()

    for (lap, driver), lap_df in df.groupby(["lap_number", "driver_number"]):
        temps = add_temp_data(
            cfg["brake_model"], lap_df, 1 / cfg["resampling"]["target_hz"]
        )
        lap_df["brake_temp_c"] = temps
        df_w_temp = pd.concat([df_w_temp, lap_df])

    print(df_w_temp.head())

    df_w_temp.to_parquet(cfg["output"]["with_brakes_parquet"])
