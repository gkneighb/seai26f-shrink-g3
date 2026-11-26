import sys
import csv
import json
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
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+")]
    feat_idx = [i for i, h in enumerate(header)
                if i not in goal_idx and not h.endswith("X")]
    X = np.array([[to_float(r[i]) if i < len(r) else float("nan") for i in feat_idx]
                  for r in rows])
    X = np.nan_to_num(X, nan=0.0)
    G = np.array([[to_float(r[i]) if i < len(r) else 0.0 for i in goal_idx]
                  for r in rows])
    G = np.nan_to_num(G, nan=0.0)
    y = G.sum(axis=1)
    return X, y


def run(path, subset=None):
    header, rows = load(path)
    X, y = build(header, rows)
    order = list(range(len(rows))) if subset is None else [i for i in subset if 0 <= i < len(rows)]
    flagged = []
    seen_idx = []
    preds_hist = []
    model = None
    warmup = 20
    for k, i in enumerate(order):
        if len(seen_idx) >= warmup:
            if model is None or k % 10 == 0:
                model = RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                              random_state=0, n_jobs=-1)
                model.fit(X[seen_idx], y[seen_idx])
            p = float(model.predict(X[i:i + 1])[0])
            if len(preds_hist) >= 10:
                thr = np.quantile(preds_hist, 0.75)
                if p >= thr and len(flagged) < 0.25 * (k + 1):
                    flagged.append(i)
            preds_hist.append(p)
        seen_idx.append(i)
    print(f"Processed {len(order)} rows; flagged {len(flagged)} likely smelly methods "
          f"(Is_LM+ / Is_FE+) for review.")
    return flagged


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = [int(a) for a in sys.argv[2:]]
    flagged = run(sys.argv[1], subset)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
