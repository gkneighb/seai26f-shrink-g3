import sys
import json
import itertools

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import parse_float, GOAL
from ask4 import row_features

MARGIN = 0.02


def fmt(v):
    return int(v) if float(v).is_integer() else float(v)


def candidates(col, cur, maxn=25):
    u = np.unique(col)
    if len(u) > maxn:
        u = np.unique(np.quantile(col, np.linspace(0, 1, maxn)))
    return [float(x) for x in u if x != cur]


def analyse(path, row):
    header, rows = load(path)
    gi = header.index(GOAL)
    feat_idx = [j for j, h in enumerate(header) if j != gi and not h.endswith("X")]
    X = np.array([row_features(r, feat_idx) for r in rows], float)
    ys = [parse_float(r[gi]) if len(r) > gi else None for r in rows]
    known = [i for i, y in enumerate(ys) if y is not None]
    median = float(np.median([ys[i] for i in known]))
    train = [i for i in known if i != row]
    model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
    model.fit(X[train], np.array([ys[i] for i in train]))
    x0 = X[row].copy()
    p0 = float(model.predict([x0])[0])
    actual = ys[row]
    offset = (actual - p0) if actual is not None else 0.0
    cur = actual if actual is not None else p0
    print(f"Median bill over all rows: {median:.4g}")
    print(f"Row {row}: {'actual' if actual is not None else 'predicted'} bill {cur:.4g}")
    if cur <= median:
        print("This config is already at or under the typical bill; no change needed.")
        return {}
    target = median * (1 - MARGIN)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    cands = [candidates(X[:, k], x0[k]) for k in range(len(feat_idx))]

    def search(combos):
        best = None
        for combo in combos:
            lists = [cands[k] for k in combo]
            rowsx, costs, vals = [], [], []
            for vs in itertools.product(*lists):
                x = x0.copy()
                c = 0.0
                for k, v in zip(combo, vs):
                    x[k] = v
                    c += abs(v - x0[k]) / sd[k]
                rowsx.append(x)
                costs.append(c)
                vals.append(vs)
            if not rowsx:
                continue
            pr = model.predict(np.array(rowsx)) + offset
            for p, c, vs in zip(pr, costs, vals):
                if p <= target and (best is None or c < best[0]):
                    best = (c, combo, vs, float(p))
        return best

    nf = len(feat_idx)
    best = search([(k,) for k in range(nf)])
    if best is None:
        best = search(list(itertools.combinations(range(nf), 2)))
    if best is None:
        # greedy fallback: repeatedly apply the single change that lowers the bill most
        x = x0.copy()
        changed = {}
        for _ in range(nf):
            bp, bk, bv = None, None, None
            for k in range(nf):
                if k in changed:
                    continue
                for v in cands[k]:
                    xx = x.copy()
                    xx[k] = v
                    p = float(model.predict([xx])[0]) + offset
                    if bp is None or p < bp:
                        bp, bk, bv = p, k, v
            if bk is None:
                break
            x[bk] = bv
            changed[bk] = bv
            if bp <= target:
                break
        best = (0, tuple(changed), tuple(changed.values()), bp)
    c, combo, vs, p = best
    changes = {}
    for k, v in zip(combo, vs):
        name = header[feat_idx[k]]
        changes[name] = fmt(v)
        print(f"Change {name}: {fmt(x0[k])} -> {fmt(v)}")
    print(f"Estimated bill after change: {p:.4g} (typical {median:.4g})")
    return changes


def main():
    path = sys.argv[1]
    row = int(sys.argv[2])
    changes = analyse(path, row)
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
