"""Basic unit tests for data loading, leakage-safe features, splits, and baseline models."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline import (
    build_features,
    build_sequences,
    load_stock_data,
    time_train_test_split,
    train_baselines,
)

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "financial_forecasting_dataset.csv"


def test_load_stock_data_filters_and_sorts():
    df = load_stock_data(DATA_PATH, ticker="AAPL")
    assert len(df) == 500
    assert df["Ticker"].unique().tolist() == ["AAPL"]
    assert df["Date"].is_monotonic_increasing
    assert df["Close"].isna().sum() == 0


def test_build_features_drops_final_day_and_has_expected_columns():
    df = load_stock_data(DATA_PATH, ticker="AAPL")
    df_model, feat_cols = build_features(df, n_lags=30, rolling_window=5)

    # 500 rows minus 30 initial lag rows minus 1 final row without tomorrow's close = 469
    assert len(df_model) == 469
    assert len(feat_cols) == 33
    assert df_model[feat_cols].isna().sum().sum() == 0
    assert set(df_model["Target"].unique()).issubset({0, 1})
    # Final date (2021-05-14) must be excluded because tomorrow's close is unknown
    assert df_model["Date"].max() < df["Date"].max()


def test_build_features_prevents_cross_ticker_leakage():
    dates = pd.date_range("2020-01-01", periods=10, freq="D")
    df_multi = pd.DataFrame(
        {
            "Date": list(dates) * 2,
            "Ticker": ["AAA"] * 10 + ["BBB"] * 10,
            "Close": list(range(10, 20)) + list(range(100, 110)),
        }
    )
    df_model, _ = build_features(df_multi, n_lags=2, rolling_window=2)

    # For BBB, lag_1 must come from BBB (>= 100), never from AAA (< 20)
    bbb = df_model[df_model["Ticker"] == "BBB"]
    assert len(bbb) == 7  # 10 - 2 lag rows - 1 last row
    assert (bbb["lag_1"] >= 100).all()
    assert (bbb["lag_2"] >= 100).all()


def test_time_split_and_sequence_alignment():
    df = load_stock_data(DATA_PATH, ticker="AAPL")
    df_model, feat_cols = build_features(df, n_lags=30, rolling_window=5)
    X_train, X_test, y_train, y_test, split_idx = time_train_test_split(
        df_model, feat_cols, train_ratio=0.8
    )

    assert len(X_train) + len(X_test) == len(df_model)
    assert df_model["Date"].iloc[split_idx - 1] < df_model["Date"].iloc[split_idx]

    X_tr_seq, X_te_seq, y_tr_seq, y_te_seq = build_sequences(
        np.vstack([X_train, X_test]),
        np.concatenate([y_train, y_test]),
        seq_len=30,
        split_idx=split_idx,
    )

    assert X_tr_seq.shape[1:] == (30, 33)
    assert X_te_seq.shape[1:] == (30, 33)
    # LSTM test targets must match the exact same test window as LR and RF
    np.testing.assert_array_equal(y_te_seq, y_test)


def test_train_baselines_returns_valid_metrics():
    df = load_stock_data(DATA_PATH, ticker="AAPL")
    df_model, feat_cols = build_features(df, n_lags=30, rolling_window=5)
    X_train, X_test, y_train, y_test, _ = time_train_test_split(df_model, feat_cols)

    results = train_baselines(X_train, y_train, X_test, y_test, random_state=42)
    expected_models = {"Majority-Class Baseline", "Logistic Regression", "Random Forest"}
    assert set(results.keys()) == expected_models

    for name, info in results.items():
        for metric_name in ("Accuracy", "Precision", "Recall"):
            val = info["metrics"][metric_name]
            assert 0.0 <= val <= 1.0, f"{name} {metric_name} out of range: {val}"
