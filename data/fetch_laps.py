import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import yaml
from pathlib import Path
import pandas as pd
import time


def load_config(path: str = "data/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def fetch_data(cfg_f1, session):
    resp_sid = session.get(
        f"{cfg_f1['base_url']}/sessions",
        params={
            "country_name": cfg_f1["country_name"],
            "session_name": cfg_f1["session_name"],
            "year": cfg_f1["year"],
        },
        timeout=30,
    )
    resp_sid.raise_for_status()
    sessions = resp_sid.json()
    session_key = sessions[0]["session_key"]
    rows = []
    max_laps = cfg_f1.get("max_laps_per_driver", 15)
    resp_lap = session.get(
        f"{cfg_f1['base_url']}/laps",
        params={
            "session_key": session_key,
        },
        timeout=30,
    )

    resp_lap.raise_for_status()
    laps = resp_lap.json()
    drivers = cfg_f1["driver_numbers"]
    max_laps = cfg_f1["max_laps_per_driver"]
    for driver in drivers:
        count = 0
        for lap in laps:
            if count == max_laps:
                break
            if (
                lap["driver_number"] == driver
                and not lap["is_pit_out_lap"]
                and lap["lap_number"] > 1
                and lap["lap_duration"] is not None
            ):
                start_dt = pd.to_datetime(lap["date_start"])

                end_dt = start_dt + pd.to_timedelta(lap["lap_duration"], unit="s")

                start_iso = start_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")
                end_iso = end_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")
                url = f"{cfg_f1['base_url']}/car_data?session_key={session_key}&driver_number={driver}&date>={start_iso}&date<={end_iso}"
                car_res = session.get(url)

                car_res.raise_for_status()
                car_datas = car_res.json()
                time.sleep(0.5)

                count += 1

                for car_data in car_datas:
                    rows.append(
                        {
                            "driver_number": driver,
                            "lap_number": lap["lap_number"],
                            "speed": car_data["speed"],
                            "rpm": car_data["rpm"],
                            "throttle": car_data["throttle"],
                            "n_gear": car_data["n_gear"],
                            "brake": car_data["brake"],
                            "date": car_data["date"],
                        }
                    )

                print(f"collected {count}...")

    df_raw = pd.DataFrame(rows)

    print(df_raw.head())
    return df_raw


def create_session():
    session = requests.Session()
    # Retry up to 5 times on connection/DNS errors or server rate-limits (429, 500, 502, 503, 504)
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1,  # Waits 1s, 2s, 4s, 8s, 16s between retries
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def resample_data(lap_df: pd.DataFrame, target_hz, continuous_cols, discrete_cols):
    lap_df = lap_df.copy()

    lap_df["date"] = pd.to_datetime(lap_df["date"], format="ISO8601")
    lap_df = lap_df.set_index("date").sort_index()
    lap_df = lap_df[~lap_df.index.duplicated(keep="first")]
    lap_df["brake"] = (lap_df["brake"] > 0).astype(float)

    lap_df_cr = (
        lap_df[continuous_cols]
        .resample(f"{1000 // target_hz}ms")
        .interpolate("time")
        .bfill()
    )
    lap_df_dr = lap_df[discrete_cols].resample(f"{1000 // target_hz}ms").ffill().bfill()

    df_resampled = pd.concat([lap_df_cr, lap_df_dr], axis=1)
    df_resampled.insert(
        0, "time_s", (df_resampled.index - df_resampled.index[0]).total_seconds()
    )
    df_resampled = df_resampled.reset_index(drop=True)
    print(df_resampled.head())
    return df_resampled


# df_raw=fetch_data(cfg["openf1"],session)
# df_raw.to_parquet(cfg["output"]["raw_parquet"],index=False)


if __name__ == "__main__":
    cfg = load_config()

    session = create_session()
    # df_raw=fetch_data(cfg["openf1"],session)
    # df_raw.to_parquet(cfg["output"]["raw_parquet"],index=False)
    df = pd.read_parquet(cfg["output"]["raw_parquet"])
    final_df = pd.DataFrame()

    for (lap, driver), df_ in df.groupby(["lap_number", "driver_number"]):
        resampled_df = resample_data(
            df_,
            target_hz=cfg["resampling"]["target_hz"],
            continuous_cols=cfg["resampling"]["continuous_cols"],
            discrete_cols=cfg["resampling"]["discrete_cols"],
        )
        resampled_df[["lap_number", "driver_number"]] = [lap, driver]
        final_df = pd.concat([final_df, resampled_df])

    final_df.to_parquet(cfg["output"]["processed_parquet"], index=False)

    print(final_df.head)
