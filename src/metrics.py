import numpy as np
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)
from .risk import high_risk_mask

def high_risk_recall(y_true, y_pred):
    truth = np.asarray(high_risk_mask(y_true), dtype=bool)
    pred = np.asarray(high_risk_mask(y_pred), dtype=bool)
    denom = truth.sum()
    return float(((truth & pred).sum() / denom)) if denom else float("nan")

def evaluate(y_true, y_pred, labels=None):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_precision": float(p),
        "weighted_recall": float(r),
        "weighted_f1": float(f),
        "high_risk_recall": high_risk_recall(y_true, y_pred),
        "n_test": int(len(y_true)),
    }
