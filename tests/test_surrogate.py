import csv
import json
import subprocess
import sys

import numpy as np
import pytest
import joblib

from cavity.data import FEATURES, TARGETS, read_data, write_csv
from cavity.models import fit_response, predict_response
from cavity.prediction import predict_points


def test_console_template(tmp_path):
    path = tmp_path / "template.csv"
    command = ["cavity", "template", "--out", str(path)]
    subprocess.run(command, check=True, cwd=tmp_path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.reader(stream)) == [["shape_id", "group_id"] + FEATURES + TARGETS]
    result = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path)
    assert result.returncode != 0
    assert "Template output exists" in result.stderr


def dataset(path, n=24):
    rng = np.random.default_rng(9)
    X = rng.normal(size=(n, 40))
    rows = []
    for i, x in enumerate(X):
        mean = 4 + 0.2 * np.tanh(x[0]) + 0.1 * x[1]
        rows.append({"shape_id": f"s{i}", "group_id": f"g{i // 2}",
                     **dict(zip(FEATURES, x)), "mean_depth": mean,
                     "max_depth": mean + 1 + 0.1 * np.tanh(x[2])})
    write_csv(path, rows)
    return rows


def test_reject_bad_labels_and_duplicates(tmp_path):
    path = tmp_path / "data.csv"
    rows = dataset(path)
    rows[0]["max_depth"] = 0
    write_csv(path, rows)
    with pytest.raises(ValueError, match="max_depth"):
        read_data(path, training=True)
    rows = dataset(path)
    for key in FEATURES:
        rows[1][key] = rows[0][key]
    write_csv(path, rows)
    with pytest.raises(ValueError, match="Duplicate coordinate"):
        read_data(path, training=True)


def test_scaled_prediction_roundtrip():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(16, 40))
    y = 100 + 20 * X[:, 0]
    m = fit_response(X, y, "gpr", {"nu": 1.5}, 1, 100)
    pred, std = predict_response(m, X, with_std=True)
    assert pred.shape == std.shape == (16,)
    assert np.isfinite(std).all() and np.all(std >= 0)
    assert np.mean(abs(pred - y)) < np.std(y)


def test_cli_train_predict_and_group_isolation(tmp_path):
    path = tmp_path / "data.csv"
    rows = dataset(path)
    out = tmp_path / "run"
    subprocess.run([sys.executable, "-m", "cavity", "train", "--data", str(path), "--out", str(out),
                    "--folds", "2", "--max-iter", "150"], check=True, cwd=tmp_path)
    report = json.loads((out / "report.json").read_text())
    group_by_id = {r["shape_id"]: r["group_id"] for r in rows}
    assert {group_by_id[i] for i in report["development_ids"]}.isdisjoint(
        {group_by_id[i] for i in report["test_ids"]})
    X, _, ids, _ = read_data(path, training=True)
    dev_rows = [i for i, sid in enumerate(ids) if sid in report["development_ids"]]
    for method in ("gpr", "mlp"):
        bundle = joblib.load(out / f"{method}.joblib")
        for response in bundle["models"]:
            for member in response:
                scaler = member["pipeline"].steps[0][1]
                np.testing.assert_allclose(scaler.mean_, X[dev_rows].mean(axis=0))
        dest = tmp_path / f"{method}.csv"
        subprocess.run([sys.executable, "-m", "cavity", "predict", "--model", str(out / f"{method}.joblib"),
                        "--data", str(path), "--out", str(dest)], check=True, cwd=tmp_path)
        with open(dest, encoding="utf-8-sig") as f:
            predictions = list(csv.DictReader(f))
        assert len(predictions) == len(rows)
        assert np.isfinite([float(r["mean_depth"]) for r in predictions]).all()
        assert "physical_violation" in predictions[0]
        assert "heldout_test" in report["methods"][method]["max_depth"]
        single = predict_points(out / f"{method}.joblib", X[0].reshape(20, 2))
        assert single[0]["mean_depth"] == pytest.approx(float(predictions[0]["mean_depth"]))
        with pytest.raises(ValueError, match="Expected points"):
            predict_points(out / f"{method}.joblib", np.zeros((19, 2)))
