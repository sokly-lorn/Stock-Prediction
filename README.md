# Stock-Prediction: Classical ML vs. LSTM for Next-Day Direction

## Overview
This project predicts whether `AAPL`'s next-day closing price will finish higher than today's (`1` = Up, `0` = Down) and compares a Majority-Class Baseline, Logistic Regression, Random Forest, and an LSTM network.

The focus is on a clean, leakage-free time-series workflow: chronological splits, training-only scaling, aligned evaluation windows across all models, and honest comparison against simple baselines.

> **Note:** This repository is for research and educational purposes only. It is not financial advice and is not intended for live trading.

---

## Problem Statement
Given recent historical closing prices and simple technical indicators for `AAPL`, predict next-day closing direction:
- `1` — Tomorrow's close > Today's close
- `0` — Tomorrow's close <= Today's close

The final date in the series (where tomorrow's close is unknown) is dropped rather than labeled `0`.

---

## Dataset
- **File:** `data/financial_forecasting_dataset.csv` (1,500 rows across `AAPL`, `GOOGL`, and `TSLA`, 500 daily rows per ticker from `2020-01-01` to `2021-05-14`, no missing values).
- **Columns:** `Date`, `Ticker`, `Open`, `High`, `Low`, `Close`, `Volume`, plus macroeconomic indicators.
- **Notebook scope:** Filtered to `AAPL` (500 rows → 469 modeling rows after 30-day lags and dropping the final unlabeled day).

---

## Project Structure
```text
Stock-Prediction/
├── data/
│   └── financial_forecasting_dataset.csv
├── notebooks/
│   ├── stock_prediction.ipynb
│   └── Theoritical Background.md
├── results/
│   ├── model_comparison.csv
│   └── model_comparison.png
├── requirements.txt
├── .gitignore
└── README.md
```

Paths inside the notebook are relative to `notebooks/` so it runs right after cloning.

---

## Methodology
1. **Exploratory Data Analysis & Cleaning**
   - Filter to `AAPL`, sort chronologically by `Date`, verify missing values, and inspect closing price trends and daily return distributions.
2. **Feature Engineering (33 features)**
   - 30 lagged closing prices (`lag_1` through `lag_30`)
   - 1-day percentage return (`return_1d`)
   - 5-day rolling mean (`rolling_mean_5`) and 5-day rolling standard deviation (`rolling_std_5`)
3. **Chronological Split & Scaling**
   - 80/20 time-ordered split: **375 training days** (`2020-01-31` to `2021-02-08`) and **94 test days** (`2021-02-09` to `2021-05-13`; 49 Up, 45 Down).
   - `StandardScaler` (for Logistic Regression) and `MinMaxScaler` (for LSTM) are fitted on training data only.
   - Sliding 30-day LSTM windows (`(346, 30, 33)` train, `(94, 30, 33)` test) are aligned so every model is evaluated on the exact same 94 test dates.
4. **Models & Metrics**
   - **Majority-Class Baseline** (`DummyClassifier(strategy="most_frequent")`)
   - **Logistic Regression** (`StandardScaler` + L-BFGS)
   - **Random Forest** (300 trees, unscaled)
   - **LSTM** (`LSTM(64)` → `Dropout(0.3)` → `Dense(32, relu)` → `Dropout(0.2)` → `Dense(1, sigmoid)` with `EarlyStopping`)
   - Evaluated with **Accuracy**, **Precision**, and **Recall**.

---

## Results

All metrics come from running `notebooks/stock_prediction.ipynb` end-to-end on the same 94-day held-out `AAPL` test window (`results/model_comparison.csv`):

| Model                   | Accuracy | Precision | Recall |
|-------------------------|----------|-----------|--------|
| Majority-Class Baseline | 0.4787   | 0.0000    | 0.0000 |
| Logistic Regression     | 0.6489   | 0.6905    | 0.5918 |
| Random Forest           | 0.6702   | 0.6957    | 0.6531 |
| LSTM                    | 0.5000   | 0.5200    | 0.5306 |

![Model comparison chart](results/model_comparison.png)

### Key Takeaways
- **Classical baselines are hard to beat on small tabular time series:** Logistic Regression (64.9% accuracy) and Random Forest (67.0% accuracy) comfortably outperform both the Majority-Class Baseline (47.9%) and the LSTM (50.0%).
- **Deep learning needs more data:** With only 346 training sequences, the LSTM sits near chance and shows much higher run-to-run variance than simpler classical models.
- **Simple baselines come first:** Comparing against a naive majority-class baseline and strong classical models immediately shows whether extra model complexity is paying off.

---

## Limitations & Next Steps
- Single-ticker evaluation (`AAPL`) on a 500-day dataset without transaction costs, slippage, or portfolio backtesting.
- Single 80/20 chronological split; walk-forward (rolling) validation would give a better estimate of stability.
- Only price-derived features are used; volume and the macroeconomic columns in the CSV are left for future experiments.

---

## How to Run
```bash
git clone https://github.com/sokly-lorn/Stock-Prediction.git
cd Stock-Prediction
pip install -r requirements.txt
jupyter notebook notebooks/stock_prediction.ipynb
```
