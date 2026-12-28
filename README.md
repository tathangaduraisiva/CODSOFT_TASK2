# FraudGuard AI: Intelligent Credit Card Fraud Detection System

CodSoft Machine Learning Internship, Task 2.

## Problem and objectives
Fraud is rare and costly. The goal is to classify transactions as legitimate or fraudulent, compare Logistic Regression, Decision Tree and Random Forest, and serve the best one in a Streamlit dashboard.

## Features
Overview, single-transaction prediction, model comparison, filterable analytics.

## Dataset
`fraudTrain.csv` and `fraudTest.csv` (simulated card transactions, Kaggle "Credit Card Transactions Fraud Detection Dataset"). Target: `is_fraud`. The CSVs are not committed.

The training copy used here is corrupted from line 861,234 onwards, so only the 861,232 rows before it were used (4,908 fraud). Test: 555,719 rows (2,145 fraud). No duplicates or missing values among the rows used.

## Setup and run
1. `pip install -r requirements.txt` (Python 3.12)
2. Put both CSVs in `dataset/`
3. `python -m src.train_model`
4. `streamlit run app.py`
5. Tests: `python -m tests.test_project`

## Structure
`src/preprocessing.py` (loading, features), `src/train_model.py` (training, evaluation), `src/prediction.py`, `app.py`, `models/`, `reports/`, `visualizations/`, `tests/`.

## Method
- Features: amount, hour, day, month, weekday, age, customer-merchant distance, city population, category.
- Names, card number, address, gender, job and transaction ID are not model inputs. `unix_time` is not used.
- Scaling and one-hot encoding sit inside a pipeline fitted on training data only.
- The earliest 80% of training rows fit the models; the latest 20% validate them.
- Imbalance (about 0.57% fraud) is handled with class weights. SMOTE was not used. Without handling, a model can score high accuracy while missing fraud.
- Hyperparameters and decision thresholds are chosen on validation; the model with the highest validation PR-AUC wins. The test set is used only for final reporting.

## Results
|model|split|accuracy|precision|recall|f1|roc_auc|pr_auc|fp|fn|
|---|---|---|---|---|---|---|---|---|---|
|logistic_regression|validation|0.9855|0.1918|0.6747|0.2987|0.9215|0.1393|2246|257|
|decision_tree|validation|0.9981|0.9316|0.6380|0.7573|0.9803|0.8172|37|286|
|random_forest|validation|0.9984|0.8534|0.7886|0.8197|0.9955|0.8636|107|167|
|logistic_regression|test|0.9849|0.1608|0.6914|0.2610|0.9051|0.1163|7738|662|
|decision_tree|test|0.9981|0.8742|0.6056|0.7155|0.9692|0.7630|187|846|
|random_forest|test|0.9984|0.8179|0.7473|0.7810|0.9928|0.8222|357|542|

## Screenshots
Add your own after running the app.

## Limitations
Simulated US data; incomplete training file; small hyperparameter grid; no card-history features; risk scores are uncalibrated. Not a production system.

## Future work
Spending-history features, calibration, gradient boosting, drift monitoring.

## Acknowledgement
Developed as part of the CodSoft Machine Learning Internship.
