import sys
import csv
import json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_float(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else np.nan
    except Exception:
        return np.nan


def build(header, rows):
    n = len(rows)
    tcol = header.index("Aws-theano-")
    y = np.array([to_float(r[tcol]) if tcol < len(r) else np.nan for r in rows])
    feats = []
    for j, h in enumerate(header):
        if j == tcol or h.endswith("X"):
            continue
        raw = [(r[j].strip() if j < len(r) else "?") for r in rows]
        vals = np.array([to_float(v) if v != "?" else np.nan for v in raw])
        nonmiss = [v for v in raw if v != "?" and v != ""]
        if len(nonmiss) and np.isnan(vals[[v not in ("?", "") for v in raw]]).any():
            cats = {c: i for i, c in enumerate(sorted(set(nonmiss)))}
            vals = np.array([cats.get(v, np.nan) for v in raw], dtype=float)
        med = np.nanmedian(vals) if not np.all(np.isnan(vals)) else 0.0
        vals = np.where(np.isnan(vals), med, vals)
        feats.append(vals)
    X = np.column_stack(feats) if feats else np.zeros((n, 1))
    return X, y


def score(X, y):
    from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
    from sklearn.model_selection import KFold
    ok = np.where(~np.isnan(y))[0]
    Xo, yo = X[ok], y[ok]
    pred = np.zeros(len(ok))
    k = min(10, len(ok))
    kf = KFold(n_splits=k, shuffle=True, random_state=0)
    for tr, te in kf.split(Xo):
        ps = []
        for M in (RandomForestRegressor, ExtraTreesRegressor):
            m = M(n_estimators=200, random_state=0, n_jobs=-1, min_samples_leaf=2)
            m.fit(Xo[tr], yo[tr])
            ps.append(m.predict(Xo[te]))
        pred[te] = np.mean(ps, axis=0)
    res = yo - pred
    s = np.abs(res - np.median(res))
    scores = np.full(len(y), -np.inf)
    scores[ok] = s
    return scores, np.full(len(y), np.nan), pred, ok


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, y = build(header, rows)
    scores, _, pred, ok = score(X, y)
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        try:
            cand = [int(a) for a in sys.argv[2:]]
        except ValueError:
            pass
    cand = [i for i in cand if 0 <= i < len(rows) and np.isfinite(scores[i])]
    order = sorted(cand, key=lambda i: -scores[i])
    top = order[:5]
    predfull = {int(i): p for i, p in zip(ok, pred)}
    print("Rows whose bill deviates most from what their settings predict "
          "(out-of-fold model residuals):")
    for i in top:
        print(f"row {i}: actual {y[i]:.4g}, expected {predfull[i]:.4g}, deviation {scores[i]:.4g}")
    print("RESULT " + json.dumps({"strange": [int(i) for i in top]}))


if __name__ == "__main__":
    main()
