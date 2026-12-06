"""20-point geometry regression: independent GPR and MLP response models."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import warnings
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [name for i in range(1, 21) for name in (f"x{i}", f"y{i}")]
TARGETS = ["mean_depth", "max_depth"]
VERSION = 1


def read_data(path, training=False):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)):
            raise ValueError("Duplicate CSV column names.")
        required = FEATURES + (["shape_id"] + TARGETS if training else [])
        missing = set(required) - set(columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Empty CSV.")
    if any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError("CSV row lengths must match the header.")
    try:
        X = np.array([[float(r[c]) for c in FEATURES] for r in rows])
        Y = np.array([[float(r[c]) for c in TARGETS] for r in rows]) if training else None
    except (ValueError, TypeError) as exc:
        raise ValueError("Coordinate/target columns must contain numeric values.") from exc
    if not np.isfinite(X).all() or (Y is not None and not np.isfinite(Y).all()):
        raise ValueError("NaN and infinity are not allowed.")
    ids = [r.get("shape_id", str(i)) for i, r in enumerate(rows)]
    if training:
        if any(not s.strip() for s in ids) or len(set(ids)) != len(ids):
            raise ValueError("Training shape_id must be nonempty and unique: one row per shape.")
        if np.any(Y < 0) or np.any(Y[:, 1] < Y[:, 0]):
            raise ValueError("Require max_depth >= mean_depth >= 0.")
        if len(np.unique(np.round(X, 12), axis=0)) != len(X):
            raise ValueError("Duplicate coordinate rows: remove repeated shapes before training.")
    groups = np.array([r.get("group_id", s) for r, s in zip(rows, ids)])
    if any(not str(g).strip() for g in groups):
        raise ValueError("group_id cannot be blank when provided.")
    return X, Y, ids, groups


def candidates(method):
    if method == "gpr":
        return [{"nu": 1.5}, {"nu": 2.5}]
    return [
        {"hidden": [8], "alpha": 0.1},
        {"hidden": [8], "alpha": 1.0},
        {"hidden": [16], "alpha": 1.0},
    ]


def fit_response(X, y, method, config, seed, max_iter):
    target_scaler = StandardScaler().fit(y.reshape(-1, 1))
    z = target_scaler.transform(y.reshape(-1, 1)).ravel()
    if method == "gpr":
        # Isotropic kernel avoids estimating 40 independent length scales on 100 shapes.
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=5.0, length_scale_bounds=(1e-2, 1e3), nu=config["nu"]
        ) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-8, 1))
        estimator = GaussianProcessRegressor(
            kernel=kernel, alpha=1e-8, normalize_y=False,
            n_restarts_optimizer=0, random_state=seed,
        )
    else:
        estimator = MLPRegressor(
            hidden_layer_sizes=tuple(config["hidden"]), activation="tanh",
            solver="lbfgs", alpha=config["alpha"], max_iter=max_iter,
            max_fun=max(15000, max_iter * 20), random_state=seed,
        )
    model = make_pipeline(StandardScaler(), estimator)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, z)
    messages = [str(w.message) for w in caught]
    return {"pipeline": model, "target_scaler": target_scaler, "warnings": messages}


def predict_response(model, X, with_std=False):
    pipeline, scaler = model["pipeline"], model["target_scaler"]
    if with_std:
        Xt = pipeline.steps[0][1].transform(X)
        z, std = pipeline.steps[-1][1].predict(Xt, return_std=True)
        return scaler.inverse_transform(z.reshape(-1, 1)).ravel(), std * scaler.scale_[0]
    z = pipeline.predict(X)
    return scaler.inverse_transform(z.reshape(-1, 1)).ravel()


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


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(args):
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory is nonempty; choose a new run directory.")
    X, Y, ids, groups = read_data(args.data, training=True)
    if len(X) < 12 or len(np.unique(groups)) < 8:
        raise ValueError("Need at least 12 shapes and 8 independent groups for this workflow.")
    if not 0 < args.test_fraction < 0.5 or args.folds < 2:
        raise ValueError("Require 0 < test-fraction < 0.5 and folds >= 2.")
    dev, test = next(GroupShuffleSplit(
        n_splits=1, test_size=args.test_fraction, random_state=args.seed
    ).split(X, Y, groups))
    if len(np.unique(groups[dev])) < args.folds:
        raise ValueError("Too few development groups for requested folds.")
    splits = list(GroupKFold(args.folds).split(X[dev], Y[dev], groups[dev]))
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "format_version": VERSION,
        "data_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "numpy": np.__version__},
        "settings": vars(args), "n_shapes": len(X), "n_features": X.shape[1],
        "development_ids": [ids[i] for i in dev], "test_ids": [ids[i] for i in test],
        "methods": {},
    }
    all_predictions = [{"shape_id": ids[i], "mean_depth": Y[i, 0], "max_depth": Y[i, 1]}
                       for i in test]
    for method in args.methods:
        method_report, response_models = {}, []
        test_pred = np.zeros((len(test), 2))
        for j, target in enumerate(TARGETS):
            trials, best = [], None
            for config in candidates(method):
                oof = np.zeros(len(dev))
                fold_scores, notices = [], []
                # Compare candidates using the SAME predefined seed ensemble.
                seeds = [args.seed] if method == "gpr" else [args.seed, args.seed + 1, args.seed + 2]
                for a, b in splits:
                    members = [fit_response(X[dev[a]], Y[dev[a], j], method, config, seed,
                                            args.max_iter) for seed in seeds]
                    pred = np.mean([predict_response(m, X[dev[b]]) for m in members], axis=0)
                    oof[b] = pred
                    fold_scores.append(scores(Y[dev[b], j], pred))
                    notices.extend(w for m in members for w in m["warnings"])
                result = {"config": config, "oof": scores(Y[dev, j], oof),
                          "folds": fold_scores, "warning_count": len(notices),
                          "warning_examples": list(dict.fromkeys(notices))[:5]}
                trials.append(result)
                if best is None or result["oof"]["rmse"] < best["oof"]["rmse"]:
                    best = result
            members = [fit_response(X[dev], Y[dev, j], method, best["config"], seed,
                                    args.max_iter) for seed in seeds]
            test_pred[:, j] = np.mean([predict_response(m, X[test]) for m in members], axis=0)
            response_models.append(members)
            method_report[target] = {
                "selected_config": best["config"], "selection_cv": best["oof"],
                "candidates": trials, "heldout_test": scores(Y[test, j], test_pred[:, j]),
                "final_training_warnings": [w for m in members for w in m["warnings"]],
            }
            print(f"{method}/{target}: test {method_report[target]['heldout_test']}", flush=True)
        bundle = {
            "format_version": VERSION, "method": method, "features": FEATURES,
            "targets": TARGETS, "models": response_models,
            "train_min": X[dev].min(axis=0), "train_max": X[dev].max(axis=0),
            "sklearn_version": sklearn.__version__,
        }
        joblib.dump(bundle, out / f"{method}.joblib")
        method_report["test_physical_violation_count"] = violations(test_pred)
        report["methods"][method] = method_report
        for row, pred in zip(all_predictions, test_pred):
            row.update({f"{method}_{t}": float(pred[j]) for j, t in enumerate(TARGETS)})
    write_csv(out / "test_predictions.csv", all_predictions)
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved models and report to {out}")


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


def template(args):
    path = Path(args.out)
    if path.exists():
        raise ValueError("Template output exists.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerow(["shape_id", "group_id"] + FEATURES + TARGETS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("template", help="Write CSV header; no fabricated training data")
    p.add_argument("--out", required=True)
    p = sub.add_parser("train")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--methods", nargs="+", choices=["gpr", "mlp"], default=["gpr", "mlp"])
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-iter", type=int, default=2000)
    p = sub.add_parser("predict")
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    try:
        {"train": train, "predict": predict, "template": template}[args.command](args)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
