# Telecom Customer Churn Prediction with a Neural Network

Predicts which customers of a telecom company are likely to leave (churn), using an artificial neural network built in TensorFlow/Keras, with exploratory analysis and a business reading of the model's errors.

## Dataset

- IBM Telco Customer Churn dataset: **7,043 customers**, 20 features (contract type, tenure, services, billing, charges)
- Target: `Churn` (1,869 Yes vs 5,174 No, about **26.5% churn**), so the classes are imbalanced
- 80/20 train/test split (1,409 test customers)

## Approach

1. **Cleaning:** converted `TotalCharges` to numeric and filled missing values with the median; dropped `customerID`
2. **Encoding and scaling:** label-encoded categorical columns and standardised features
3. **EDA:** contract type vs churn, tenure vs churn, monthly-charges distribution
4. **Model:** feed-forward ANN, Dense(16, ReLU) -> Dense(8, ReLU) -> Dense(1, sigmoid), Adam optimiser, binary cross-entropy, 20 epochs with a 20% validation split

## Results (test set)

| Metric | Value |
|---|---|
| Accuracy | **80.7%** |
| Churn class: precision / recall / F1 | 0.66 / 0.56 / 0.61 |
| Non-churn class: precision / recall / F1 | 0.85 / 0.89 / 0.87 |

Training and validation loss converged closely (about 0.41 each), so the model was not overfitting.

## Business insights

- Customers on **month-to-month contracts** churn far more than those on one- or two-year contracts.
- **New customers** (low tenure) are the most likely to leave.
- **Higher monthly charges** go with a higher chance of churn.
- **False negatives cost more than false positives.** Missing a customer who is about to leave loses revenue, while a wrongly flagged customer only costs a retention offer. That makes churn-class recall the metric to improve.

## Next steps

- Raise churn recall with class weights or a lower decision threshold
- One-hot encode nominal features instead of label encoding
- Fit the scaler on the training split only, and add early stopping
- Compare against logistic regression and gradient boosting baselines

## Tech stack

Python, TensorFlow/Keras, scikit-learn, Pandas, NumPy, Matplotlib, Jupyter

## Run it

```bash
pip install -r requirements.txt
jupyter notebook
```

Download `telco_churn.csv` (IBM Telco Customer Churn, available on Kaggle) into the project folder first.

## Note

Built as a course project for the M.Sc. in Data Science & AI at BITS Pilani.
