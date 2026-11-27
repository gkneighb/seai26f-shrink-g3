import sys
import csv
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_float(s):
    s = s.strip()
    if s == "?" or s == "":
        return np.nan
    try:
        return float(s)
    except ValueError:
        return None


def build(header, rows):
    gi = len(header) - 1
    for i, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            gi = i
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i in range(len(header)) if i != gi and i not in ignore]
    cats = {}
    X = np.full((len(rows), len(feats)), np.nan)
    y = np.full(len(rows), np.nan)
    for r, row in enumerate(rows):
        for j, c in enumerate(feats):
            v = row[c] if c < len(row) else "?"
            fv = to_float(v)
            if fv is None:
                d = cats.setdefault(c, {})
                fv = float(d.setdefault(v.strip(), len(d)))
            X[r, j] = fv
        if gi < len(row):
            g = to_float(row[gi])
            if g is not None:
                y[r] = g
    X = np.where(np.isnan(X), -1e9, X)
    return X, y


def run(path):
    header, rows = load(path)
    X, y = build(header, rows)
    minimize = not header[-1].endswith("+")
    if not minimize:
        y = -y
    flagged = []
    model = None
    thr = None
    since = 0
    warm = 10
    for t in range(len(rows)):
        known = [i for i in range(t) if not np.isnan(y[i])]
        flag = False
        if len(known) >= warm:
            if model is None or since >= 5:
                idx = np.array(known)
                model = RandomForestRegressor(
                    n_estimators=100, min_samples_leaf=2, random_state=0, n_jobs=1
                ).fit(X[idx], y[idx])
                thr = np.percentile(y[idx], 25)
                since = 0
            preds = np.array([e.predict(X[t:t + 1])[0] for e in model.estimators_])
            flag = float(np.mean(preds <= thr)) > 0.5
            since += 1
        if flag:
            flagged.append(t)
    print(f"Rows seen: {len(rows)}; flagged as likely cheap: {len(flagged)}")
    print("Flagged rows:", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
