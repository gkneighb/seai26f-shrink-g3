import sys
import csv
import json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if any(c.strip() for c in r)]
    return header, data


def to_float(s):
    s = s.strip()
    if s == "" or s == "?":
        return np.nan
    try:
        return float(s)
    except ValueError:
        return None


def build(header, data):
    goal_idx = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    gi = goal_idx[0]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i in range(len(header)) if i != gi and i not in ignore
             and i not in goal_idx]
    y = np.array([to_float(r[gi]) if to_float(r[gi]) is not None else np.nan
                  for r in data], dtype=float)
    cols = []
    for i in feats:
        vals = [r[i] if i < len(r) else "?" for r in data]
        nums = [to_float(v) for v in vals]
        if all(n is not None for n in nums):
            a = np.array(nums, dtype=float)
        else:
            cats = {}
            a = np.array([np.nan if v.strip() == "?" else
                          cats.setdefault(v.strip(), len(cats)) for v in vals],
                         dtype=float)
        if np.isnan(a).any():
            med = np.nanmedian(a) if not np.isnan(a).all() else 0.0
            a = np.where(np.isnan(a), med, a)
        cols.append(a)
    X = np.column_stack(cols)
    return X, y


def scores(X, y):
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.model_selection import KFold
    ok = ~np.isnan(y)
    t = y.copy()
    if np.all(t[ok] > 0):
        t = np.log(t)
    n = len(y)
    pred = np.full(n, np.nan)
    idx = np.where(ok)[0]
    kf = KFold(n_splits=10, shuffle=True, random_state=0)
    for tr, te in kf.split(idx):
        a, b = idx[tr], idx[te]
        p = []
        rf = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1,
                                   min_samples_leaf=2)
        rf.fit(X[a], t[a])
        p.append(rf.predict(X[b]))
        gb = GradientBoostingRegressor(random_state=0, loss="huber")
        gb.fit(X[a], t[a])
        p.append(gb.predict(X[b]))
        pred[b] = np.mean(p, axis=0)
    res = t - pred
    r = res[ok]
    med = np.median(r)
    mad = np.median(np.abs(r - med)) * 1.4826 + 1e-12
    z = np.zeros(n)
    z[ok] = np.abs(res[ok] - med) / mad
    return z, pred


def main():
    path = sys.argv[1]
    header, data = load(path)
    X, y = build(header, data)
    z, pred = scores(X, y)
    order = list(np.argsort(-z))
    top = [int(i) for i in order[:5]]
    print("Rows whose bill is least consistent with their settings "
          "(out-of-fold model residual, robust z-score):")
    for i in top:
        print(f"  row {i}: bill={y[i]}, robust z={z[i]:.2f}")
    if len(sys.argv) > 2:
        for a in sys.argv[2:]:
            try:
                i = int(a)
                print(f"  requested row {i}: bill={y[i]}, robust z={z[i]:.2f}")
            except (ValueError, IndexError):
                pass
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
