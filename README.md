# Bank Marketing Term Deposit Prediction (Logistic Regression)

End-to-end binary classification project predicting whether a bank client will subscribe to a term deposit (`y`: `yes` / `no`) using client demographics, financial history, campaign metrics, and macroeconomic indicators.

## Key Highlights
- **Data Cleaning:** Loaded semicolon-delimited dataset (`41,199` rows × `21` columns), removed `22` corrupted/duplicate rows (`41,177` clean rows), and engineered `was_contacted_before` for `pdays == 999`.
- **Class Imbalance:** Handled the `88.74%` (`no`) vs. `11.26%` (`yes`) imbalance using `class_weight='balanced'`.
- **Leakage Prevention:** Evaluated models both **with** and **without** `duration` (call length is unknown prior to dialing), recommending the **pre-call** model for real-world campaign targeting.
- **Reproducible Pipeline:** Wrapped `StandardScaler`, `OneHotEncoder(drop='first')`, and `LogisticRegression` inside a scikit-learn `Pipeline`.

## Model Performance (80/20 Stratified Split)

| Model | Accuracy | Precision (`yes`) | Recall (`yes`) | F1 (`yes`) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Pre-call (Standard) | 0.8985 | 0.6503 | 0.2144 | 0.3225 | 0.8000 |
| **Pre-call (Balanced)** *(Recommended)* | **0.8303** | **0.3591** | **0.6455** | **0.4615** | **0.8000** |
| With `duration` (Standard) | 0.9093 | 0.6511 | 0.4203 | 0.5108 | 0.9392 |
| With `duration` (Balanced) | 0.8643 | 0.4494 | 0.9084 | 0.6013 | 0.9409 |

## Top Subscription Drivers (Pre-call Balanced Odds Ratios)
- **Positive:** `month_mar` (`4.41x`), `cons.price.idx` (`2.99x`), `poutcome_success` (`1.98x`), `month_aug` (`1.90x`), `month_dec` (`1.81x`), `euribor3m` (`1.53x`)
- **Negative:** `emp.var.rate` (`0.11x`), `contact_telephone` (`0.52x`), `month_jun` (`0.57x`), `month_may` (`0.65x`), `month_nov` (`0.70x`)

## Files
- `Bank_Marketing_Term_Deposit_Prediction.ipynb` — Full Google Colab notebook with step-by-step code & explanations
- `roc_confusion_matrix.png` — Summary visualization (target balance, ROC curve, confusion matrix, coefficients)

## How to Run
1. Open `Bank_Marketing_Term_Deposit_Prediction.ipynb` in Google Colab or Jupyter Notebook.
2. Upload `bank-additional-full.csv` (semicolon-separated) when prompted in Cell 1.
3. Run all cells sequentially.
