# Results Summary

Executed from `notebooks/stock_prediction.ipynb` on `data/financial_forecasting_dataset.csv` (`AAPL`).

- **Training window:** `2020-01-31` to `2021-02-08` (375 days; 185 Up, 190 Down)
- **Test window:** `2021-02-09` to `2021-05-13` (94 days; 49 Up, 45 Down)
- **LSTM sequences:** `(346, 30, 33)` train, `(94, 30, 33)` test (aligned to the exact same 94 test dates)

| Model | Accuracy | Precision | Recall |
|---|---:|---:|---:|
| Majority-Class Baseline | 0.4787 | 0.0000 | 0.0000 |
| Logistic Regression | 0.6489 | 0.6905 | 0.5918 |
| Random Forest | 0.6702 | 0.6957 | 0.6531 |
| LSTM | 0.6702 | 0.6667 | 0.7347 |

## Takeaways
- Logistic Regression and Random Forest both outperform the Majority-Class Baseline cleanly on Accuracy, Precision, and Recall.
- Once the 30-day LSTM window and test split were aligned with the classical models, LSTM matched Random Forest on Accuracy (0.6702) with higher Recall (0.7347) and slightly lower Precision (0.6667).
- Because the training set only has 346 sequences, the LSTM shows much more run-to-run variance than the classical models and does not reliably beat Random Forest.

## Saved Files
- `results/model_comparison.csv` — exact metrics table
- `results/model_comparison.png` — grouped bar chart of Accuracy, Precision, and Recall

*Educational/research experiment only — not financial advice.*
