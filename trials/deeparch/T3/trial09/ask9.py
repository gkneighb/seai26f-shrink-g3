import sys
import csv
import json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    return header, rows


def to_float(v):
    try:
        return float(v)
    except Exception:
        return np.nan


def build(header, rows):
    target = header.index("Aws-theano-")
    feat_idx = [i for i, h in enumerate(header)
                if i != target and not h.endswith("X")]
    n = len(rows)
    X = np.full((n, len(feat_idx)), np.nan)
    for j, ci in enumerate(feat_idx):
        raw = [(r[ci].strip() if ci < len(r) else "?") for r in rows]
        vals = [to_float(v) if v != "?" else np.nan for v in raw]
        if all((np.isnan(v) and r == "?") or not np.isnan(v)
               for v, r in zip(vals, raw)):
            X[:, j] = vals
        else:
            cats = {}
            for k, r in enumerate(raw):
                if r == "?":
                    continue
                X[k, j] = cats.setdefault(r, len(cats))
    y = np.array([to_float(r[target].strip()) if target < len(r) else np.nan
                  for r in rows])
    return X, y


def residuals(X, y):
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.model_selection import KFold
    ok = np.isfinite(y)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    Xi = np.where(np.isnan(X), med, X)
    idx = np.where(ok)[0]
    pred = np.zeros(len(y))
    kf = KFold(n_splits=min(10, len(idx)), shuffle=True, random_state=0)
    for tr, te in kf.split(idx):
        a, b = idx[tr], idx[te]
        p = 0
        m1 = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)
        m1.fit(Xi[a], y[a])
        m2 = GradientBoostingRegressor(random_state=0)
        m2.fit(Xi[a], y[a])
        p = 0.5 * m1.predict(Xi[b]) + 0.5 * m2.predict(Xi[b])
        pred[b] = p
    res = np.full(len(y), np.nan)
    res[ok] = y[ok] - pred[ok]
    return res, pred


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, y = build(header, rows)
    res, pred = residuals(X, y)
    score = np.abs(res)
    score = np.where(np.isfinite(score), score, -1)
    order = list(np.argsort(-score, kind="stable"))
    top = [int(i) for i in order[:5]]
    print("Rows whose bill deviates most from what their settings predict "
          "(out-of-fold model residuals):")
    for i in top:
        print(f"row {i}: actual {y[i]:.4g}, expected {pred[i]:.4g}, "
              f"residual {res[i]:+.4g}")
    for a in sys.argv[2:]:
        try:
            i = int(a)
            print(f"requested row {i}: actual {y[i]:.4g}, expected {pred[i]:.4g}, "
                  f"residual {res[i]:+.4g}")
        except Exception:
            pass
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
