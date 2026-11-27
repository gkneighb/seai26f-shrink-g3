import sys
import json
import itertools

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL


def fmt(v):
    v = float(v)
    return int(v) if v == int(v) else v


def analyse(header, rows, target):
    n = len(header)
    gi = header.index(GOAL)
    feat_idx = [i for i, h in enumerate(header)
                if i != gi and not h.endswith("X")]
    X, y, allv = [], [], []
    for r in rows:
        if len(r) < n:
            r = list(r) + ["?"] * (n - len(r))
        v = to_float(r[gi])
        if v is not None:
            allv.append(v)
            X.append([to_float(r[i]) for i in feat_idx])
            y.append(v)
    med_bill = float(np.median(allv))
    medians = []
    for j in range(len(feat_idx)):
        col = [x[j] for x in X if x[j] is not None]
        medians.append(float(np.median(col)) if col else 0.0)

    def imp(x):
        return [medians[j] if v is None else v for j, v in enumerate(x)]

    Xa = np.array([imp(x) for x in X], dtype=float)
    ya = np.array(y)
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
    model.fit(Xa, ya)

    r = rows[target]
    if len(r) < n:
        r = list(r) + ["?"] * (n - len(r))
    x0 = np.array(imp([to_float(r[i]) for i in feat_idx]), dtype=float)
    actual = to_float(r[gi])
    base = float(model.predict(x0[None, :])[0])
    cur = actual if actual is not None else base
    info = dict(median=med_bill, actual=actual, base=base)
    if cur <= med_bill and base <= med_bill:
        return info, {}, base

    sd = Xa.std(axis=0)
    sd[sd == 0] = 1.0
    grids = []
    for j in range(len(feat_idx)):
        u = np.unique(Xa[:, j])
        if len(u) > 15:
            u = np.unique(np.quantile(Xa[:, j], np.linspace(0, 1, 15)))
        u = [v for v in u if v != x0[j]]
        grids.append(u)

    margin = 1e-9
    for k in (1, 2, 3):
        best = None
        if k < 3:
            combos = itertools.combinations(range(len(feat_idx)), k)
        else:
            imps = np.argsort(-model.feature_importances_)[:6]
            combos = itertools.combinations(sorted(imps), 3)
        for cols in combos:
            cands = list(itertools.product(*[grids[j] for j in cols]))
            if not cands:
                continue
            M = np.tile(x0, (len(cands), 1))
            for ci, j in enumerate(cols):
                M[:, j] = [c[ci] for c in cands]
            p = model.predict(M)
            for idx in np.where(p < med_bill - margin)[0]:
                cost = sum(abs(cands[idx][ci] - x0[j]) / sd[j]
                           for ci, j in enumerate(cols))
                if best is None or cost < best[0]:
                    best = (cost, cols, cands[idx], float(p[idx]))
        if best is not None:
            cost, cols, vals, p = best
            ch = {header[feat_idx[j]]: fmt(v) for j, v in zip(cols, vals)}
            return info, ch, p
    return info, {}, base


def main():
    path = sys.argv[1]
    target = int(sys.argv[2])
    header, rows = load(path)
    info, ch, newp = analyse(header, rows, target)
    act = info["actual"]
    print(f"Row {target}: " +
          (f"actual bill {act:.4f}, " if act is not None else "") +
          f"model estimate {info['base']:.4f}; typical (median) bill "
          f"{info['median']:.4f}")
    if ch:
        print("Smallest knob change that gets it under the typical bill:")
        for k, v in ch.items():
            print(f"  set {k} -> {v}")
        print(f"Estimated bill after change: {newp:.4f}")
    else:
        print("No change needed or no change found that brings it under.")
    print("RESULT " + json.dumps({"changes": ch}))


if __name__ == "__main__":
    main()
