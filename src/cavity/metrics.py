"""Regression metrics and physical ordering checks."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def scores(y, pred):
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "r2": float(r2_score(y, pred)) if len(y) > 1 and np.ptp(y) > 0 else None,
        "max_underprediction": float(max(0, np.max(y - pred))),
        "bias_pred_minus_true": float(np.mean(pred - y)),
    }


def violations(pred):
    return int(np.sum((pred[:, 0] < 0) | (pred[:, 1] < 0) | (pred[:, 1] < pred[:, 0])))
