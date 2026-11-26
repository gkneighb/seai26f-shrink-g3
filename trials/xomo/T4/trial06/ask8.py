import sys
import json
import itertools

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import to_num
from ask2 import build


def analyse(path, row):
    header, rows, goals, feats = build(path)
    ri = [i for i, h in enumerate(header) if h == "RISKS-"][0]

    def fv(r):
        return [np.nan if (i >= len(r) or to_num(r[i]) is None) else to_num(r[i]) for i in feats]

    known = [n for n, r in enumerate(rows) if ri < len(r) and to_num(r[ri]) is not None]
    risks = np.array([to_num(rows[n][ri]) for n in known], float)
    thresh = float(np.quantile(risks, 0.75))
    X = np.array([fv(rows[n]) for n in known], float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    Xf = np.where(np.isnan(X), med, X)
    m = RandomForestRegressor(n_estimators=200, random_state=1, n_jobs=1)
    m.fit(Xf, risks)

    x0 = np.array(fv(rows[row]), float)
    x0 = np.where(np.isnan(x0), med, x0)
    base_pred = float(m.predict(x0.reshape(1, -1))[0])
    actual = to_num(rows[row][ri]) if ri < len(rows[row]) else None
    if actual is None:
        actual = base_pred
    resid = actual - base_pred
    if actual < thresh:
        return header, feats, thresh, actual, {}, 0.0, True

    allX = np.array([fv(r) for r in rows], float)
    allX = np.where(np.isnan(allX), med, allX)
    rng = allX.max(axis=0) - allX.min(axis=0)
    rng = np.where(rng > 0, rng, 1.0)
    vals = []
    for k in range(len(feats)):
        u = np.unique(Xf[:, k])
        u = u[u != x0[k]]
        vals.append(u)

    best = None
    for size in (1, 2, 3):
        for cols in itertools.combinations(range(len(feats)), size):
            if any(len(vals[k]) == 0 for k in cols):
                continue
            combos = np.array(list(itertools.product(*[vals[k] for k in cols])), float)
            C = np.tile(x0, (len(combos), 1))
            cost = np.zeros(len(combos))
            for j, k in enumerate(cols):
                C[:, k] = combos[:, j]
                cost += np.abs(combos[:, j] - x0[k]) / rng[k]
            p = m.predict(C) + resid
            ok = p < thresh
            if ok.any():
                idx = np.where(ok)[0]
                b = idx[np.argmin(cost[idx])]
                if best is None or cost[b] < best[0]:
                    best = (cost[b], cols, combos[b], p[b])
        if best is not None:
            break
    if best is None:
        return header, feats, thresh, actual, None, 0.0, False
    cost, cols, cv, p = best
    changes = {header[feats[k]]: float(cv[j]) for j, k in enumerate(cols)}
    return header, feats, thresh, actual, changes, float(p), False


def fmt(v):
    return int(v) if float(v).is_integer() else v


def main():
    path = sys.argv[1]
    row = int(sys.argv[2])
    header, feats, thresh, actual, changes, p, already = analyse(path, row)
    print(f"Riskiest quarter starts at RISKS- >= {thresh:g}; row {row} has RISKS- {actual:g}.")
    if already:
        print("This plan is not in the riskiest quarter; no change needed.")
        changes = {}
    elif changes is None:
        print("No change of up to three inputs was found that gets this plan out.")
        changes = {}
    else:
        print("Smallest change (fewest inputs, then smallest move), judged by a random forest model of risk:")
        for k, v in changes.items():
            print(f"  set {k} to {fmt(v)}")
        print(f"Estimated risk after change: {p:.2f} (below {thresh:g})")
    out = {k: fmt(v) for k, v in changes.items()}
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main()
