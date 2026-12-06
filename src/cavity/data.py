"""CSV schema, validation and template generation."""
import csv
from pathlib import Path

import numpy as np

FEATURES = [name for i in range(1, 21) for name in (f"x{i}", f"y{i}")]
TARGETS = ["mean_depth", "max_depth"]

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


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def template(args):
    path = Path(args.out)
    if path.exists():
        raise ValueError("Template output exists.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerow(["shape_id", "group_id"] + FEATURES + TARGETS)
