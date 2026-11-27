import json
import sys

import numpy as np

from ask1 import load, to_float
from ask2 import fill


def run(path, subset=None):
    header, rows = load(path)
    gi = header.index("Aws-theano-")
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feat = [j for j in range(len(header)) if j != gi and j not in ignore]
    nf = len(feat)
    idx, X, y = [], [], []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        g = to_float(r[gi]) if gi < len(r) else None
        if g is None:
            continue
        idx.append(i)
        X.append([to_float(r[j]) if j < len(r) else None for j in feat])
        y.append(g)
    if len(y) < 10:
        print("Too few rows with a bill to judge.")
        print("RESULT " + json.dumps({"strange": []}))
        return
    med = []
    for j in range(nf):
        col = [r[j] for r in X if r[j] is not None]
        med.append(float(np.median(col)) if col else 0.0)
    Xf = fill(X, med)
    ya = np.array(y, dtype=float)

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold
    pred = np.zeros(len(ya))
    k = min(5, len(ya))
    for tr, te in KFold(k, shuffle=True, random_state=0).split(Xf):
        m = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
        m.fit(Xf[tr], ya[tr])
        pred[te] = m.predict(Xf[te])
    res = ya - pred
    s = np.median(np.abs(res - np.median(res))) * 1.4826 or (res.std() or 1.0)
    z = (res - np.median(res)) / s
    order = np.argsort(-np.abs(z))[:5]
    strange = [idx[o] for o in order]
    print(f"Checked {len(ya)} runs: each bill compared with a random forest "
          "prediction from the settings (out-of-fold).")
    print("Strangest runs (bill far from what settings predict):")
    for o in order:
        print(f"  row {idx[o]}: bill {ya[o]:.4g}, expected {pred[o]:.4g}, "
              f"robust z={z[o]:.1f}")
    print("RESULT " + json.dumps({"strange": strange}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    run(sys.argv[1], subset)


if __name__ == "__main__":
    main()
