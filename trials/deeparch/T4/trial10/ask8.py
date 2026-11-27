import sys
import json
import itertools

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import build_features, to_float, GOAL


def num(v):
    v = float(v)
    return int(v) if v.is_integer() else v


def candidates(col, cur, k=15):
    u = np.unique(col)
    if len(u) > k:
        u = np.unique(np.quantile(col, np.linspace(0, 1, k)))
    return [float(v) for v in u if v != cur]


def suggest(header, rows, r):
    g = header.index(GOAL)
    feat_idx = [j for j, h in enumerate(header)
                if j != g and not h.endswith("X")]
    X = build_features(header, rows, feat_idx)
    y = [to_float(row[g]) if len(row) > g else None for row in rows]
    known = [i for i, v in enumerate(y) if v is not None]
    med = float(np.median([y[i] for i in known]))
    train = [i for i in known if i != r] or known
    model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1)
    model.fit(X[train], np.array([y[i] for i in train]))
    base = float(model.predict(X[r:r + 1])[0])
    cur = X[r].copy()
    rng = X.max(axis=0) - X.min(axis=0)
    rng[rng == 0] = 1.0
    cands = [candidates(X[:, k], cur[k]) for k in range(len(feat_idx))]

    def cost(changes):
        return sum(abs(v - cur[k]) / rng[k] for k, v in changes.items())

    # single-knob
    best = None
    allsingle = []
    for k, cs in enumerate(cands):
        if not cs:
            continue
        M = np.tile(cur, (len(cs), 1))
        M[:, k] = cs
        p = model.predict(M)
        for v, pv in zip(cs, p):
            allsingle.append((float(pv), k, v))
            if pv < med:
                c = cost({k: v})
                if best is None or c < best[0]:
                    best = (c, {k: v}, float(pv))
    if best is None:
        # pairs
        for k1, k2 in itertools.combinations(range(len(feat_idx)), 2):
            if not cands[k1] or not cands[k2]:
                continue
            combos = [(a, b) for a in cands[k1] for b in cands[k2]]
            M = np.tile(cur, (len(combos), 1))
            for n, (a, b) in enumerate(combos):
                M[n, k1] = a
                M[n, k2] = b
            p = model.predict(M)
            for (a, b), pv in zip(combos, p):
                if pv < med:
                    ch = {k1: a, k2: b}
                    c = cost(ch)
                    if best is None or c < best[0]:
                        best = (c, ch, float(pv))
    if best is None and allsingle:
        pv, k, v = min(allsingle)
        best = (cost({k: v}), {k: v}, pv)
    changes = {}
    pred = base
    if best:
        changes = {header[feat_idx[k]]: num(v) for k, v in best[1].items()}
        pred = best[2]
    return med, base, y[r], changes, pred, {header[feat_idx[k]]: num(cur[k]) for k in range(len(feat_idx))}


def main():
    header, rows = load(sys.argv[1])
    r = int(sys.argv[2])
    med, base, actual, changes, pred, curvals = suggest(header, rows, r)
    print(f"Row {r}: recorded bill {actual}, model estimate {base:.4f}; typical (median) bill {med:.4f}.")
    if changes:
        print("Smallest knob change expected to bring it under typical:")
        for c, v in changes.items():
            print(f"  {c}: {curvals[c]} -> {v}")
        print(f"Estimated bill after change: {pred:.4f}")
    else:
        print("No change found.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
