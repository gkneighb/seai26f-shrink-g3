import sys
import json
from itertools import combinations

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, to_float
from ask2 import feature_indexes, build_matrix


def risk_col(header):
    return header.index("RISKS-")


def candidates(col):
    u = np.unique(col[~np.isnan(col)])
    if len(u) > 15:
        u = np.unique(np.quantile(col[~np.isnan(col)], np.linspace(0, 1, 15), method="nearest"))
    return list(u)


def fmt(v):
    v = float(v)
    return int(v) if v == int(v) else round(v, 4)


def analyse(header, rows, target):
    fi = feature_indexes(header)
    ri = risk_col(header)
    X = build_matrix(rows, fi)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xf = np.where(np.isnan(X), med, X)
    y = np.array([to_float(r[ri]) if ri < len(r) else None or np.nan for r in rows], dtype=float) \
        if False else np.array([(to_float(r[ri]) if ri < len(r) else None) if (ri < len(r) and to_float(r[ri]) is not None) else np.nan for r in rows])
    known = ~np.isnan(y)
    thr = float(np.percentile(y[known], 75))
    model = RandomForestRegressor(n_estimators=100, random_state=1, n_jobs=1, min_samples_leaf=3)
    model.fit(Xf[known], y[known])
    x0 = Xf[target].copy()
    base = float(model.predict(x0.reshape(1, -1))[0])
    actual = y[target] if known[target] else None
    rng = Xf.max(axis=0) - Xf.min(axis=0)
    rng[rng == 0] = 1.0
    goal = min(thr, base)
    cands = [candidates(Xf[:, k]) for k in range(len(fi))]

    def search(combos):
        best = None
        for combo in combos:
            vals = [[v for v in cands[k] if v != x0[k]] for k in combo]
            grid = [[]]
            for vl in vals:
                grid = [g + [v] for g in grid for v in vl]
            if not grid or not grid[0] and len(combo) > 0:
                continue
            M = np.tile(x0, (len(grid), 1))
            for j, k in enumerate(combo):
                M[:, k] = [g[j] for g in grid]
            p = model.predict(M)
            for g, pv, row in zip(grid, p, M):
                if pv < goal - 1e-9:
                    cost = sum(abs(row[k] - x0[k]) / rng[k] for k in combo)
                    if best is None or cost < best[0]:
                        best = (cost, {k: row[k] for k in combo}, float(pv))
        return best

    best = search([(k,) for k in range(len(fi))])
    if best is None:
        best = search(list(combinations(range(len(fi)), 2)))
    return fi, thr, base, actual, best


def main():
    path = sys.argv[1]
    target = int(sys.argv[2])
    header, rows = load(path)
    fi, thr, base, actual, best = analyse(header, rows, target)
    print(f"Riskiest quarter starts at RISKS- >= {thr:g}.")
    if actual is not None:
        print(f"Row {target}: actual RISKS-={actual:g}, model estimate {base:.3f}.")
    else:
        print(f"Row {target}: model-estimated RISKS-={base:.3f}.")
    changes = {}
    if best is None:
        print("No change of one or two inputs was found that lowers the predicted risk below the threshold.")
    else:
        cost, ch, pv = best
        print("Smallest change found (by size relative to each input's range):")
        for k, v in ch.items():
            name = header[fi[k]]
            old = rows[target][fi[k]]
            changes[name] = fmt(v)
            print(f"  change {name} from {old} to {fmt(v)}")
        print(f"Predicted RISKS- after change: {pv:.3f} (was {base:.3f}, threshold {thr:g}).")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
