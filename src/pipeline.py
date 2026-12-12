"""Reusable pipeline for next-day stock direction classification.

Covers data loading, leakage-safe feature engineering, chronological splitting,
baseline/classical models, and LSTM sequence preparation and training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def load_stock_data(csv_path: str | Path, ticker: str | None = "AAPL") -> pd.DataFrame:
    """Load stock price data, filter by ticker (optional), sort by Date, and drop missing prices."""
    df = pd.read_csv(csv_path)
    if "Date" not in df.columns or "Close" not in df.columns:
        raise ValueError("Dataset must contain 'Date' and 'Close' columns.")

    df["Date"] = pd.to_datetime(df["Date"])

    if ticker is not None and "Ticker" in df.columns:
        df = df[df["Ticker"] == ticker].copy()
        if df.empty:
            raise ValueError(f"Ticker '{ticker}' not found in dataset.")

    sort_cols = ["Ticker", "Date"] if (ticker is None and "Ticker" in df.columns) else ["Date"]
    df = df.sort_values(sort_cols).dropna(subset=["Date", "Close"]).reset_index(drop=True)
    return df


def _add_ticker_features(
    group: pd.DataFrame,
    n_lags: int = 30,
    rolling_window: int = 5,
) -> pd.DataFrame:
    """Compute next-day target, lagged closes, and simple technical features for one ticker."""
    g = group.sort_values("Date").copy()

    # Next-day close: keep as NaN on the final row so it is dropped instead of labeled 0
    next_close = g["Close"].shift(-1)
    g["Target"] = np.where(next_close.isna(), np.nan, (next_close > g["Close"]).astype(float))

    for k in range(1, n_lags + 1):
        g[f"lag_{k}"] = g["Close"].shift(k)

    g["return_1d"] = g["Close"].pct_change()
    g[f"rolling_mean_{rolling_window}"] = g["Close"].rolling(rolling_window).mean()
    g[f"rolling_std_{rolling_window}"] = g["Close"].rolling(rolling_window).std()
    return g


def build_features(
    df: pd.DataFrame,
    n_lags: int = 30,
    rolling_window: int = 5,
) -> tuple[pd.DataFrame, list[str]]:
    """Create leakage-safe lag and rolling features, grouped per ticker if multiple tickers exist."""
    if "Ticker" in df.columns and df["Ticker"].nunique() > 1:
        parts = [
            _add_ticker_features(group, n_lags=n_lags, rolling_window=rolling_window)
            for _, group in df.groupby("Ticker", sort=False)
        ]
        featured = pd.concat(parts, ignore_index=True)
        featured = featured.sort_values(["Date", "Ticker"]).reset_index(drop=True)
    else:
        featured = _add_ticker_features(df, n_lags=n_lags, rolling_window=rolling_window)

    lag_cols = [f"lag_{k}" for k in range(1, n_lags + 1)]
    feature_cols = lag_cols + [
        "return_1d",
        f"rolling_mean_{rolling_window}",
        f"rolling_std_{rolling_window}",
    ]

    df_model = featured.dropna(subset=feature_cols + ["Target"]).copy()
    df_model["Target"] = df_model["Target"].astype(int)
    df_model = df_model.reset_index(drop=True)
    return df_model, feature_cols


def time_train_test_split(
    df_model: pd.DataFrame,
    feature_cols: list[str],
    train_ratio: float = 0.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Split feature matrix and target chronologically without shuffling."""
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be strictly between 0 and 1.")

    ordered = df_model.sort_values("Date").reset_index(drop=True)
    X = ordered[feature_cols].to_numpy(dtype=float)
    y = ordered["Target"].to_numpy(dtype=int)

    split_idx = int(len(ordered) * train_ratio)
    if split_idx == 0 or split_idx >= len(ordered):
        raise ValueError("Not enough rows to create non-empty train and test splits.")

    return X[:split_idx], X[split_idx:], y[:split_idx], y[split_idx:], split_idx


def build_sequences(
    X: np.ndarray,
    y: np.ndarray,
    seq_len: int = 30,
    split_idx: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray]:
    """Build sliding 3D sequences where window [i - seq_len + 1 .. i] predicts target y[i].

    When `split_idx` is supplied, training sequences end strictly before `split_idx`
    and test sequences start at `split_idx`, aligning the LSTM test targets with y[split_idx:].
    """
    if len(X) != len(y):
        raise ValueError("X and y must have the same length.")
    if seq_len < 1 or seq_len >= len(X):
        raise ValueError("seq_len must be >= 1 and smaller than len(X).")

    X_seq = np.array([X[i - seq_len + 1 : i + 1] for i in range(seq_len - 1, len(X))])
    y_seq = np.array([y[i] for i in range(seq_len - 1, len(X))])

    if split_idx is None:
        return X_seq, y_seq

    if split_idx < seq_len:
        raise ValueError("split_idx must be at least seq_len to align sequence splits.")

    # Target index i maps to position (i - (seq_len - 1)) in X_seq / y_seq
    seq_split = split_idx - (seq_len - 1)
    return (
        X_seq[:seq_split],
        X_seq[seq_split:],
        y_seq[:seq_split],
        y_seq[seq_split:],
    )


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute Accuracy, Precision, and Recall for binary classification."""
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def train_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    random_state: int = 42,
) -> dict[str, dict[str, Any]]:
    """Train Majority-Class baseline, Logistic Regression, and Random Forest."""
    results: dict[str, dict[str, Any]] = {}

    # 1. Majority-Class Baseline
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_pred = dummy.predict(X_test)
    results["Majority-Class Baseline"] = {
        "model": dummy,
        "predictions": dummy_pred,
        "metrics": evaluate_predictions(y_test, dummy_pred),
    }

    # 2. Logistic Regression (fit scaler on train only)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=500, random_state=random_state)
    lr.fit(X_train_scaled, y_train)
    lr_pred = lr.predict(X_test_scaled)
    results["Logistic Regression"] = {
        "model": lr,
        "scaler": scaler,
        "predictions": lr_pred,
        "metrics": evaluate_predictions(y_test, lr_pred),
    }

    # 3. Random Forest (tree-based, no scaling required)
    rf = RandomForestClassifier(n_estimators=300, max_depth=None, random_state=random_state)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    results["Random Forest"] = {
        "model": rf,
        "predictions": rf_pred,
        "metrics": evaluate_predictions(y_test, rf_pred),
    }

    return results


def train_lstm(
    X_train_seq: np.ndarray,
    y_train_seq: np.ndarray,
    X_test_seq: np.ndarray,
    y_test_seq: np.ndarray,
    epochs: int = 100,
    batch_size: int = 32,
    patience: int = 10,
    seed: int = 42,
    verbose: int = 0,
) -> dict[str, Any]:
    """Scale sequences using training stats only and train a regularized LSTM classifier."""
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
    from tensorflow.keras.models import Sequential

    np.random.seed(seed)
    tf.random.set_seed(seed)

    n_tr, seq_len, n_feats = X_train_seq.shape
    n_te = X_test_seq.shape[0]

    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train_seq.reshape(-1, n_feats)).reshape(
        n_tr, seq_len, n_feats
    )
    X_test_scaled = scaler.transform(X_test_seq.reshape(-1, n_feats)).reshape(
        n_te, seq_len, n_feats
    )

    model = Sequential(
        [
            Input(shape=(seq_len, n_feats)),
            LSTM(64),
            Dropout(0.3),
            Dense(32, activation="relu"),
            Dropout(0.2),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train_scaled,
        y_train_seq,
        validation_split=0.2,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        shuffle=False,
        verbose=verbose,
    )

    probs = model.predict(X_test_scaled, verbose=0).ravel()
    preds = (probs >= 0.5).astype(int)

    return {
        "model": model,
        "scaler": scaler,
        "history": history,
        "probabilities": probs,
        "predictions": preds,
        "metrics": evaluate_predictions(y_test_seq, preds),
    }
