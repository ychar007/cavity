"""Shared grouped validation, model selection and model persistence."""
import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from . import VERSION
from .data import FEATURES, TARGETS, read_data, write_csv
from .metrics import scores, violations
from .models import candidates, fit_response, predict_response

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
