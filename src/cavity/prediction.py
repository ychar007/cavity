"""Load trained models and predict CSV rows or point arrays."""
from pathlib import Path

import joblib
import numpy as np
import sklearn

from . import VERSION
from .data import FEATURES, TARGETS, read_data, write_csv
from .metrics import violations
from .models import predict_response

def load_bundle(path):
    # joblib/pickle can execute code: never load artifacts from untrusted sources.
    bundle = joblib.load(path)
    if bundle.get("format_version") != VERSION or bundle.get("features") != FEATURES:
        raise ValueError("Incompatible model format.")
    if bundle["sklearn_version"] != sklearn.__version__:
        raise ValueError("Use the same scikit-learn version used for training.")
    return bundle


def prediction_rows(bundle, X, ids):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != 40 or len(X) == 0 or len(ids) != len(X):
        raise ValueError("Expected nonempty (M,40) inputs and M identifiers.")
    if not np.isfinite(X).all():
        raise ValueError("Coordinates must be finite.")
    rows = [{"shape_id": s} for s in ids]
    predictions = np.zeros((len(X), 2))
    for j, target in enumerate(TARGETS):
        models = bundle["models"][j]
        if bundle["method"] == "gpr":
            pred, std = predict_response(models[0], X, with_std=True)
            extra_name = f"{target}_gpr_std"
        else:
            values = np.array([predict_response(m, X) for m in models])
            pred, std = values.mean(axis=0), values.std(axis=0, ddof=1)
            extra_name = f"{target}_seed_spread"
        predictions[:, j] = pred
        for i, row in enumerate(rows):
            row[target] = float(pred[i])
            row[extra_name] = float(std[i])
    outside = np.any((X < bundle["train_min"]) | (X > bundle["train_max"]), axis=1)
    for i, row in enumerate(rows):
        row["outside_training_coordinate_bounds"] = bool(outside[i])
        row["physical_violation"] = bool(violations(predictions[i:i + 1]))
    return rows


def predict_points(model_path, points):
    """Predict one (20,2) contour or a batch (M,20,2); returns a list of records.

    Load only trusted model files. For repeated calls, cache load_bundle() and
    call prediction_rows(bundle, points.reshape(-1,40), ids) to avoid disk I/O.
    """
    points = np.asarray(points, dtype=float)
    if points.shape == (20, 2):
        points = points[None, :, :]
    if points.ndim != 3 or points.shape[1:] != (20, 2) or len(points) == 0:
        raise ValueError("Expected points with shape (20,2) or (M,20,2).")
    if not np.isfinite(points).all():
        raise ValueError("Coordinates must be finite.")
    return prediction_rows(load_bundle(model_path), points.reshape(-1, 40),
                           [str(i) for i in range(len(points))])


def predict(args):
    bundle = load_bundle(args.model)
    X, _, ids, _ = read_data(args.data)
    rows = prediction_rows(bundle, X, ids)
    path = Path(args.out)
    if path.exists():
        raise ValueError("Prediction output exists; choose another filename.")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(path, rows)
