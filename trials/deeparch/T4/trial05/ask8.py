import sys
import json
import itertools

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL
from ask6 import fit_model, vec


def fmt(v):
    v = float(v)
    return int(v) if v == int(v) else v


def candidates(col, cur, k=12):
    u = np.unique(col)
    if len(u) > k:
        u = np.unique(np.quantile(col, np.linspace(0, 1, k + 1)))
    return [c for c in u if c != cur]


def answer(path, row):
    header, rows = load(path)
    gi, feat_idx, model, med = fit_model(header, rows)
    ys = [to_float(r[gi]) for r in rows if gi < len(r)]
    ys = [v for v in ys if v is not None]
    typical = float(np.median(ys))
    r = rows[row]
    base = vec(r, feat_idx, med)
    y = to_float(r[gi]) if gi < len(r) else None
    pred = float(model.predict(base.reshape(1, -1))[0])
    cur = y if y is not None else pred
    print(f"Typical (median) bill: {typical:.4g}")
    print(f"Row {row}: bill {cur:.4g} (model estimate {pred:.4g})")
    if cur < typical:
        print("This config is already under the typical bill; no change needed.")
        return {}

    cols = []
    for j, k in enumerate(feat_idx):
        c = np.array([to_float(rr[k]) if k < len(rr) and to_float(rr[k]) is not None
                      else np.nan for rr in rows], dtype=float)
        c = c[~np.isnan(c)]
        sd = c.std() if len(c) and c.std() > 0 else 1.0
        cols.append((c, sd))

    def cost(j, v):
        return abs(v - base[j]) / cols[j][1]

    # single-knob changes
    best = None
    for j in range(len(feat_idx)):
        cands = candidates(cols[j][0], base[j], k=60)
        if not cands:
            continue
        T = np.tile(base, (len(cands), 1))
        T[:, j] = cands
        p = model.predict(T)
        for c, pv in zip(cands, p):
            if pv < typical:
                cs = cost(j, c)
                if best is None or cs < best[0]:
                    best = (cs, {j: c}, pv)
    if best is None:
        # pairs
        for j1, j2 in itertools.combinations(range(len(feat_idx)), 2):
            c1 = candidates(cols[j1][0], base[j1])
            c2 = candidates(cols[j2][0], base[j2])
            if not c1 or not c2:
                continue
            combos = [(a, b) for a in c1 for b in c2]
            T = np.tile(base, (len(combos), 1))
            T[:, j1] = [a for a, _ in combos]
            T[:, j2] = [b for _, b in combos]
            p = model.predict(T)
            for (a, b), pv in zip(combos, p):
                if pv < typical:
                    cs = cost(j1, a) + cost(j2, b)
                    if best is None or cs < best[0]:
                        best = (cs, {j1: a, j2: b}, pv)
    if best is None:
        # greedy fallback
        cur_v = base.copy()
        chg = {}
        for _ in range(6):
            bb = None
            for j in range(len(feat_idx)):
                cands = candidates(cols[j][0], cur_v[j])
                if not cands:
                    continue
                T = np.tile(cur_v, (len(cands), 1))
                T[:, j] = cands
                p = model.predict(T)
                i = int(np.argmin(p))
                if bb is None or p[i] < bb[0]:
                    bb = (p[i], j, cands[i])
            if bb is None:
                break
            cur_v[bb[1]] = bb[2]
            chg[bb[1]] = bb[2]
            if bb[0] < typical:
                break
        pv = float(model.predict(cur_v.reshape(1, -1))[0])
        best = (0, chg, pv)

    changes = {}
    for j, v in best[1].items():
        name = header[feat_idx[j]]
        changes[name] = fmt(v)
        print(f"Change {name}: {fmt(base[j])} -> {fmt(v)}")
    print(f"Model-estimated bill after change: {best[2]:.4g} (typical {typical:.4g})")
    return changes


def main():
    path = sys.argv[1]
    row = int(sys.argv[2])
    changes = answer(path, row)
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
