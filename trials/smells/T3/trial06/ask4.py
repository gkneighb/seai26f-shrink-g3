import sys
import csv
import json
import math

import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def to_float(v):
    try:
        return float(v)
    except ValueError:
        return float("nan")


def build(header, rows):
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feat_idx = [i for i in range(len(header))
                if i not in goal_idx and i not in ignore and header[i][:1].isupper()]
    X = np.array([[to_float(r[i]) if i < len(r) else float("nan") for i in feat_idx] for r in rows])
    X = np.nan_to_num(X, nan=0.0)
    score = np.zeros(len(rows))
    for i in goal_idx:
        sign = 1.0 if header[i].endswith("+") else -1.0
        col = np.array([to_float(r[i]) if i < len(r) else 0.0 for r in rows])
        score += sign * np.nan_to_num(col, nan=0.0)
    return X, score


def run(path, subset=None):
    header, rows = load(path)
    X, y = build(header, rows)
    n = len(rows)
    order = list(range(n)) if subset is None else [i for i in subset if 0 <= i < n]
    total = len(order)
    budget = int(math.ceil(0.25 * total))
    warmup = max(15, int(0.05 * total))
    flagged = []
    seen = []
    model = None
    last_fit = 0
    for k, idx in enumerate(order):
        if k >= warmup and len(flagged) < budget:
            if model is None or k - last_fit >= 10:
                model = RandomForestRegressor(n_estimators=100, min_samples_leaf=3,
                                              random_state=0, n_jobs=-1)
                model.fit(X[seen], y[seen])
                last_fit = k
                past_pred = model.predict(X[seen])
                thr = np.quantile(past_pred, 0.75)
            else:
                pass
            p = model.predict(X[idx:idx + 1])[0]
            if p > 0 and p >= thr:
                flagged.append(idx)
        seen.append(idx)
    hit = float(np.mean(y[flagged])) if flagged else 0.0
    base = float(np.mean(y[order])) if order else 0.0
    print(f"Rows processed: {total}; flagged: {len(flagged)}")
    print(f"Mean smell score of flagged rows: {hit:.3f} vs overall {base:.3f}")
    print("RESULT " + json.dumps({"flagged": flagged}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = [int(a) for a in sys.argv[2:]]
    run(sys.argv[1], subset)


if __name__ == "__main__":
    main()
