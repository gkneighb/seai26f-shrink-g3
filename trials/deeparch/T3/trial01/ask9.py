import sys
import csv
import json
import numpy as np
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.model_selection import KFold


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def build(header, rows):
    n = len(rows)
    tgt = len(header) - 1
    feats = []
    for j, name in enumerate(header):
        if j == tgt or name.endswith("X"):
            continue
        col = []
        ok = True
        for r in rows:
            v = r[j].strip() if j < len(r) else "?"
            if v == "?" or v == "":
                col.append(None)
            else:
                try:
                    col.append(float(v))
                except ValueError:
                    ok = False
                    col.append(v)
        if not ok:
            cats = {}
            col = [None if c is None else cats.setdefault(str(c), len(cats)) for c in col]
            col = [None if c is None else float(c) for c in col]
        arr = np.array([np.nan if c is None else c for c in col], dtype=float)
        if np.isnan(arr).all():
            continue
        med = np.nanmedian(arr)
        arr = np.where(np.isnan(arr), med, arr)
        feats.append(arr)
    X = np.column_stack(feats)
    y = np.array([float(r[tgt]) if r[tgt].strip() not in ("?", "") else np.nan for r in rows])
    return X, y


def scores(X, y):
    n = len(y)
    valid = ~np.isnan(y)
    idx = np.where(valid)[0]
    Xv, yv = X[idx], y[idx]
    pred = np.zeros(len(idx))
    cnt = 0
    for seed in range(3):
        kf = KFold(n_splits=min(10, len(idx)), shuffle=True, random_state=seed)
        p = np.zeros(len(idx))
        for tr, te in kf.split(Xv):
            m1 = RandomForestRegressor(n_estimators=150, min_samples_leaf=2, random_state=seed, n_jobs=-1)
            m2 = ExtraTreesRegressor(n_estimators=150, min_samples_leaf=2, random_state=seed, n_jobs=-1)
            m1.fit(Xv[tr], yv[tr])
            m2.fit(Xv[tr], yv[tr])
            p[te] = (m1.predict(Xv[te]) + m2.predict(Xv[te])) / 2
        pred += p
        cnt += 1
    pred /= cnt
    res = yv - pred
    med = np.median(res)
    mad = np.median(np.abs(res - med)) * 1.4826 + 1e-12
    z = np.abs(res - med) / mad
    out = np.zeros(n)
    out[idx] = z
    pr = np.full(n, np.nan)
    pr[idx] = pred
    return out, pr


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, y = build(header, rows)
    z, pred = scores(X, y)
    order = list(np.argsort(-z))
    top = [int(i) for i in order[:5]]
    print("Rows whose bill is least consistent with their settings "
          "(out-of-fold model residuals, robust z-score):")
    for i in top:
        print(f"row {i}: bill={y[i]:.4g} expected={pred[i]:.4g} score={z[i]:.2f}")
    extra = [a for a in sys.argv[2:]]
    for a in extra:
        try:
            i = int(a)
            print(f"requested row {i}: bill={y[i]:.4g} expected={pred[i]:.4g} score={z[i]:.2f}")
        except (ValueError, IndexError):
            pass
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
