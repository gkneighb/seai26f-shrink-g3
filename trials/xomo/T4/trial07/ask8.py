import json
import sys
from itertools import combinations

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, to_float
from ask2 import feature_columns, build_features


def layout(header, data):
    """Map each input column to its feature offsets (same order as build_features)."""
    info = {}
    off = 0
    for c in feature_columns(header):
        if header[c][:1].isupper():
            info[c] = ("num", off, None)
            off += 1
        else:
            raw = [r[c].strip() if c < len(r) else "?" for r in data]
            cats = sorted({x for x in raw if x not in ("?", "")})
            info[c] = ("sym", off, cats)
            off += len(cats)
    return info


def candidates(header, data, info, row, x0):
    cands = []
    for c, (kind, off, cats) in info.items():
        if header[c] == "DATA":
            continue
        raw = [r[c].strip() if c < len(r) else "?" for r in data]
        cur = raw[row]
        if kind == "num":
            vals = [to_float(x) for x in raw]
            vals = [v for v in vals if v is not None]
            if not vals:
                continue
            rng = max(vals) - min(vals)
            if rng <= 0:
                continue
            curv = to_float(cur)
            if curv is None:
                curv = float(x0[off])
            for v in sorted(set(vals)):
                if v == curv:
                    continue
                x = x0.copy()
                x[off] = v
                cands.append((c, v, abs(v - curv) / rng, {off: v}))
        else:
            for k, cat in enumerate(cats):
                if cat == cur:
                    continue
                upd = {off + j: (1.0 if j == k else 0.0) for j in range(len(cats))}
                cands.append((c, cat, 1.0, upd))
    return cands


def apply(x0, upds):
    x = x0.copy()
    for u in upds:
        for k, v in u.items():
            x[k] = v
    return x


def main():
    path = sys.argv[1]
    row = int(sys.argv[2])
    header, data = load(path)
    ri = header.index("RISKS-")
    X = build_features(header, data)
    info = layout(header, data)
    risk = [to_float(r[ri]) if ri < len(r) else None for r in data]
    tr = [n for n, v in enumerate(risk) if v is not None]
    y = np.array([risk[n] for n in tr])
    thr = float(np.quantile(y, 0.75))
    med = np.nanmedian(X[tr], axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xf = np.where(np.isnan(X), med, X)
    model = RandomForestRegressor(n_estimators=200, random_state=1, min_samples_leaf=2, n_jobs=-1)
    model.fit(Xf[tr], y)
    x0 = Xf[row].copy()
    cur_pred = float(model.predict(x0.reshape(1, -1))[0])
    actual = risk[row]
    print(f"Riskiest quarter starts at RISKS- >= {thr:g}.")
    print(f"Row {row}: RISKS- = {actual if actual is not None else 'unknown'}, model estimate {cur_pred:.3f}.")

    cands = candidates(header, data, info, row, x0)
    result = None
    for size in (1, 2, 3):
        if size == 1:
            combos = [(c,) for c in cands]
        elif size == 2:
            combos = [p for p in combinations(cands, 2) if p[0][0] != p[1][0]]
        else:
            # greedy extension from best pairs
            combos = []
        if size == 3:
            singles = [(c,) for c in cands]
            P = model.predict(np.array([apply(x0, [c[3]]) for c in cands]))
            top = [cands[i] for i in np.argsort(P)[:25]]
            combos = [p for p in combinations(top, 3) if len({q[0] for q in p}) == 3]
        if not combos:
            continue
        Xc = np.array([apply(x0, [q[3] for q in p]) for p in combos])
        P = model.predict(Xc)
        ok = [(sum(q[2] for q in combos[i]), float(P[i]), i) for i in range(len(combos)) if P[i] < thr]
        if ok:
            ok.sort()
            result = (combos[ok[0][2]], ok[0][1])
            break
    changes = {}
    if result is None:
        print("No small change of up to three inputs was predicted to leave the riskiest quarter.")
    else:
        combo, pred = result
        print("Smallest recommended change:")
        for c, v, cost, _ in combo:
            val = v if isinstance(v, str) else float(v)
            changes[header[c]] = val
            old = data[row][c].strip() if c < len(data[row]) else "?"
            print(f"  {header[c]}: {old} -> {val}")
        print(f"Predicted RISKS- after change: {pred:.3f} (threshold {thr:g}).")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
