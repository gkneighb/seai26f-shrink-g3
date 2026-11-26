import sys
import json
import itertools

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import parse_float, build_features

GOAL = "Aws-theano-"


def fmt(v):
    v = float(v)
    if v == int(v):
        return int(v)
    return float(v)


def candidates(col, cur):
    u = np.unique(col)
    if len(u) > 15:
        u = np.unique(np.quantile(col, np.linspace(0, 1, 15)))
    return [float(x) for x in u if x != cur]


def suggest(path, row):
    header, rows = load(path)
    gi = header.index(GOAL)
    feat = [j for j, h in enumerate(header) if j != gi and not h.endswith("X")]
    X = build_features(header, rows, feat)
    known, y = [], []
    for i, r in enumerate(rows):
        v = parse_float(r[gi]) if gi < len(r) else None
        if v is not None:
            known.append(i)
            y.append(v)
    y = np.array(y)
    median = float(np.median(y))
    model = RandomForestRegressor(n_estimators=300, random_state=0).fit(X[known], y)

    actual = parse_float(rows[row][gi]) if gi < len(rows[row]) else None
    base_pred = float(model.predict(X[row:row + 1])[0])
    cur_bill = actual if actual is not None else base_pred
    info = {"median": median, "current": cur_bill, "pred": base_pred}
    if cur_bill <= median:
        return {}, info, header, feat

    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    x0 = X[row].copy()
    # only numeric columns can be changed
    numeric = []
    for k, j in enumerate(feat):
        ok = all(parse_float(r[j]) is not None or (j < len(r) and r[j].strip() in ("?", ""))
                 for r in rows if j < len(r))
        if ok:
            numeric.append(k)
    cands = {k: candidates(X[:, k], x0[k]) for k in numeric}

    best = None  # (cost, changes dict k->val, pred)
    for size in (1, 2, 3):
        if size == 3:
            # greedy: take best single-feature moves by prediction, combine top few
            top = []
            for k in numeric:
                if not cands[k]:
                    continue
                M = np.tile(x0, (len(cands[k]), 1))
                M[:, k] = cands[k]
                p = model.predict(M)
                top.append((p.min(), k, cands[k][int(p.argmin())]))
            top.sort()
            top = top[:6]
            combos = itertools.combinations(top, 3)
            for c in combos:
                x = x0.copy()
                for _, k, v in c:
                    x[k] = v
                p = float(model.predict(x[None, :])[0])
                if p < median:
                    cost = sum(abs(v - x0[k]) / sd[k] for _, k, v in c)
                    if best is None or cost < best[0]:
                        best = (cost, {k: v for _, k, v in c}, p)
            break
        for ks in itertools.combinations([k for k in numeric if cands[k]], size):
            grids = list(itertools.product(*[cands[k] for k in ks]))
            M = np.tile(x0, (len(grids), 1))
            for a, k in enumerate(ks):
                M[:, k] = [g[a] for g in grids]
            p = model.predict(M)
            for gidx, g in enumerate(grids):
                if p[gidx] < median:
                    cost = sum(abs(g[a] - x0[k]) / sd[k] for a, k in enumerate(ks))
                    if best is None or cost < best[0]:
                        best = (cost, dict(zip(ks, g)), float(p[gidx]))
        if best is not None:
            break

    if best is None:
        return None, info, header, feat
    info["new_pred"] = best[2]
    return best[1], info, header, feat


def main():
    path = sys.argv[1]
    row = int(sys.argv[2])
    header, rows = load(path)
    changes, info, header, feat = suggest(path, row)
    print(f"Typical (median) bill: {info['median']:.4f}")
    print(f"Row {row}: current bill {info['current']:.4f} "
          f"(model estimate {info['pred']:.4f})")
    out = {}
    if changes == {}:
        print("This config is already at or under the typical bill; no change needed.")
    elif changes is None:
        print("No small knob change found that the model expects to get under the typical bill.")
    else:
        print("Smallest recommended change:")
        for k, v in changes.items():
            j = feat[k]
            old = rows[row][j].strip()
            print(f"  {header[j]}: {old} -> {fmt(v)}")
            out[header[j]] = fmt(v)
        print(f"Expected bill after change: {info['new_pred']:.4f} (under {info['median']:.4f})")
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main()
