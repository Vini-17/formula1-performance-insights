"""Evaluate every saved model on the processed test set and print the comparison table."""
import joblib
import pandas as pd
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
                             recall_score, f1_score, matthews_corrcoef)

MODELS = {
    "Logistic Regression": "logistic_regression",
    "Decision Tree":       "decision_tree",
    "kNN":                 "knn",
    "Naive Bayes":         "gaussian_nb",
    "Random Forest":       "random_forest",
    "XGBoost":             "xgboost",
}

df = pd.read_csv("data/processed/f1_test.csv")
y = df["podium_finish"]
X = df.drop(columns=["podium_finish"])

print(f"test rows: {len(df)}  positives: {int(y.sum())} ({y.mean():.1%})")
print(f"{'Model':<22}{'Acc':>8}{'AUC':>9}{'Prec':>9}{'Recall':>9}{'F1':>9}{'MCC':>9}")
print("-" * 75)
rows = {}
for label, fname in MODELS.items():
    m = joblib.load(f"models/{fname}.pkl")
    pred = m.predict(X)
    proba = m.predict_proba(X)[:, 1]
    r = dict(
        acc=accuracy_score(y, pred),
        auc=roc_auc_score(y, proba),
        prec=precision_score(y, pred, zero_division=0),
        rec=recall_score(y, pred, zero_division=0),
        f1=f1_score(y, pred, zero_division=0),
        mcc=matthews_corrcoef(y, pred),
    )
    rows[label] = r
    print(f"{label:<22}{r['acc']:>8.3f}{r['auc']:>9.4f}{r['prec']:>9.4f}"
          f"{r['rec']:>9.4f}{r['f1']:>9.4f}{r['mcc']:>9.4f}")

best = max(rows, key=lambda k: rows[k]["f1"])
print("-" * 75)
print(f"best F1: {best}  F1={rows[best]['f1']:.4f}  MCC={rows[best]['mcc']:.4f}")
