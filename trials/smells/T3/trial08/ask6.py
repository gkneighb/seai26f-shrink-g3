import csv
import json
import sys

import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def analyse(path, a, b):
    header, raw = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i in range(len(header)) if i not in goals and i not in ignore
             and header[i][:1].isupper()]
    X = np.array([[to_num(r[i]) for i in feats] for r in raw], dtype=float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]

    def gscore(r):
        s = 0.0
        for i in goals:
            v = to_num(r[i])
            if np.isnan(v):
                v = 0.0
            s += v if header[i].endswith("+") else -v
        return s

    y = np.array([gscore(r) for r in raw])
    model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1)
    model.fit(X, y)
    pred = model.predict(X[[a, b]])

    ya, yb = y[a], y[b]
    if ya != yb:
        better = "a" if ya > yb else "b"
    else:
        better = "a" if pred[0] >= pred[1] else "b"

    sd = X.std(axis=0)
    sd[sd == 0] = 1
    diff = np.abs(X[a] - X[b]) / sd
    contrib = model.feature_importances_ * diff
    order = [k for k in np.argsort(-contrib) if contrib[k] > 0][:5]

    print("Goal columns:", ", ".join(header[i] for i in goals))
    for name, r in (("a", a), ("b", b)):
        print(f"Row {r} ({name}): " + ", ".join(f"{header[i]}={raw[r][i]}" for i in goals))
    print(f"Model-predicted smell score: a={pred[0]:.3f}, b={pred[1]:.3f}")
    print(f"Row {a if better == 'a' else b} ({better}) is the more smelly method (better for finding smells).")
    print("Metrics that most separate the two methods (weighted by model importance):")
    reasons = []
    for k in order:
        col = feats[k]
        va, vb = raw[a][col], raw[b][col]
        print(f"  {header[col]}: a={va}, b={vb}")
        reasons.append({"column": header[col], "a": va, "b": vb})
    print("To act: reduce the size, complexity, and foreign-data access shown above "
          "(split long methods, cut branching/nesting, move logic next to the data it uses).")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    analyse(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))


if __name__ == "__main__":
    main()
