import itertools
import json
import sys

import numpy as np

from ask1 import load, to_float
from ask2 import fill


def grid_for(col, cur):
    v = col[~np.isnan(col)]
    u = np.unique(v)
    if len(u) > 20:
        q = np.quantile(v, np.linspace(0, 1, 21))
        u = np.unique([u[np.abs(u - x).argmin()] for x in q])
    return [float(x) for x in u if x != cur]


def fmt(x):
    return int(x) if float(x).is_integer() else float(x)


def run(path, row):
    header, rows = load(path)
    gi = header.index("Aws-theano-")
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feat = [j for j in range(len(header)) if j != gi and j not in ignore]
    nf = len(feat)
    if row < 0 or row >= len(rows):
        print("Row out of range.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    def getx(i):
        r = rows[i]
        return [to_float(r[j]) if j < len(r) else None for j in feat]

    def getg(i):
        r = rows[i]
        return to_float(r[gi]) if gi < len(r) else None

    allg = [getg(i) for i in range(len(rows))]
    allg = [g for g in allg if g is not None]
    typical = float(np.median(allg))

    X, y = [], []
    for i in range(len(rows)):
        g = getg(i)
        if i == row or g is None:
            continue
        X.append(getx(i))
        y.append(g)
    med = []
    for j in range(nf):
        col = [r[j] for r in X if r[j] is not None]
        med.append(float(np.median(col)) if col else 0.0)
    Xf = fill(X, med)
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=1)
    model.fit(Xf, np.array(y, dtype=float))

    x0 = fill([getx(row)], med)[0]
    p0 = float(model.predict([x0])[0])
    actual = getg(row)
    print(f"Row {row}: actual bill {actual if actual is not None else 'unknown'}, "
          f"model estimate {p0:.4g}; typical (median) bill {typical:.4g}.")
    if p0 < typical and (actual is None or actual < typical):
        print("Already under the typical bill; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    sd = Xf.std(axis=0)
    sd[sd == 0] = 1.0
    grids = [grid_for(Xf[:, k], x0[k]) for k in range(nf)]
    target = typical

    best = None  # (ncols, dist, ks, vals, pred)
    for size in (1, 2):
        cands = []
        for ks in itertools.combinations(range(nf), size):
            combos = list(itertools.product(*[grids[k] for k in ks]))
            if not combos:
                continue
            M = np.tile(x0, (len(combos), 1))
            for c, k in enumerate(ks):
                M[:, k] = [cb[c] for cb in combos]
            P = model.predict(M)
            for cb, p in zip(combos, P):
                if p < target:
                    d = sum(abs(v - x0[k]) / sd[k] for v, k in zip(cb, ks))
                    cands.append((d, ks, cb, float(p)))
        if cands:
            d, ks, cb, p = min(cands, key=lambda t: t[0])
            best = (size, d, ks, cb, p)
            break

    if best is None:
        # greedy fallback: repeatedly apply the change giving the lowest prediction
        cur = x0.copy()
        ks_used = []
        for _ in range(nf):
            bp, bk, bv = None, None, None
            for k in range(nf):
                if not grids[k]:
                    continue
                M = np.tile(cur, (len(grids[k]), 1))
                M[:, k] = grids[k]
                P = model.predict(M)
                a = int(np.argmin(P))
                if bp is None or P[a] < bp:
                    bp, bk, bv = float(P[a]), k, grids[k][a]
            if bk is None:
                break
            cur[bk] = bv
            if bk not in ks_used:
                ks_used.append(bk)
            if bp < target:
                break
        best = (len(ks_used), 0, tuple(ks_used), tuple(cur[k] for k in ks_used), bp)

    _, _, ks, vals, p = best
    changes = {}
    print("Smallest change found (fewest knobs, then smallest relative move):")
    for k, v in zip(ks, vals):
        name = header[feat[k]]
        changes[name] = fmt(v)
        print(f"  {name}: {fmt(x0[k])} -> {fmt(v)}")
    ok = "under" if p < target else "not quite under"
    print(f"Model-estimated bill after change: {p:.4g} ({ok} typical {typical:.4g}).")
    print("RESULT " + json.dumps({"changes": changes}))


def main():
    if len(sys.argv) < 3:
        print("usage: script.py <csv> <row>")
        return
    run(sys.argv[1], int(sys.argv[2]))


if __name__ == "__main__":
    main()
