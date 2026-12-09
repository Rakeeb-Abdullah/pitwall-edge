import numpy as np
import pandas as pd
import pytest

EXPECTED_FAULTS = {
    "normal",
    "brake_drift",
    "sensor_spike",
    "sensor_dropout",
    "stuck_sensor",
}


@pytest.fixture(scope="module")
def splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load all three dataset splits once per test module."""
    return (
        pd.read_parquet("data/processed/train.parquet"),
        pd.read_parquet("data/faults/val.parquet"),
        pd.read_parquet("data/faults/test.parquet"),
    )


def test_no_nulls(splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]) -> None:
    for df in splits:
        assert df.isna().sum().sum() == 0, "Dataset contains null values"


def test_uniform_10hz_grid(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    train_df, val_df, _ = splits
    for df in (train_df, val_df):
        sample_ids = df["scenario_id"].unique()[:5]
        for sid in sample_ids:
            dts = df.loc[df["scenario_id"] == sid, "time_s"].diff().dropna().to_numpy()
            assert np.allclose(dts, 0.1, atol=1e-3), f"Non-10Hz spacing in {sid}"


def test_no_lap_leakage(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    train_df, val_df, test_df = splits
    keys = lambda d: set(zip(d["driver_number"], d["lap_number"]))
    tr_keys, va_keys, te_keys = keys(train_df), keys(val_df), keys(test_df)

    assert tr_keys.isdisjoint(va_keys), "Leakage between train and val"
    assert tr_keys.isdisjoint(te_keys), "Leakage between train and test"
    assert va_keys.isdisjoint(te_keys), "Leakage between val and test"


def test_train_is_clean(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    train_df, _, _ = splits
    assert train_df["is_anomaly"].sum() == 0, "Train split contains anomalies"
    assert set(train_df["fault_type"].unique()) == {"normal"}


def test_all_faults_present(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    _, val_df, test_df = splits
    assert set(val_df["fault_type"].unique()) == EXPECTED_FAULTS
    assert set(test_df["fault_type"].unique()) == EXPECTED_FAULTS
