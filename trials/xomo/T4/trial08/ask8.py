import sys
import json
from itertools import combinations

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, to_num
from ask2 import feature_matrix
from ask4 import goal_cols


def fmt(v):
    return int(v) if float(v).is_integer() else float(v)


def analyse(path, row):
    header, data = load(path)
    goals = goal_cols(header)
    ri = header.index("RISKS-")
    feats = [i for i, h in enumerate(header) if i not in goals and not h.endswith("X")]
    X = feature_matrix(header, data, feats)
    risk = [to_num(r[ri]) if ri < len(r) else None for r in data]
    known = [n for n, v in enumerate(risk) if v is not None]
    y = np.array([risk[n] for n in known])
    thr = float(np.quantile(y, 0.75))
    model = RandomForestRegressor(n_estimators=200, random_state=1, min_samples_leaf=2, n_jobs=-1)
    model.fit(X[known], y)
    base = X[row].copy()
    base_pred = float(model.predict(base[None, :])[0])
    cur = risk[row]

    # candidate values per feature column: (encoded, raw output)
    cands = []
    for j, i in enumerate(feats):
        numeric = header[i][:1].isupper()
        seen = {}
        for n, r in enumerate(data):
            s = r[i].strip() if i < len(r) else "?"
            if s in ("?", ""):
                continue
            if numeric:
                v = to_num(s)
                if v is None:
                    continue
                seen[v] = fmt(v)
            else:
                seen[float(X[n, j])] = s
        rng = (max(seen) - min(seen)) if numeric and seen else 1.0
        rng = rng or 1.0
        opts = []
        for enc, out in seen.items():
            if enc == base[j]:
                continue
            cost = abs(enc - base[j]) / rng if numeric else 1.0
            opts.append((enc, out, cost))
        cands.append(opts)

    def search(cols, k):
        best = None
        combos = []
        for sub in combinations(cols, k):
            lists = [cands[j] for j in sub]
            if any(not l for l in lists):
                continue
            idx = [0] * k
            def rec(d, cur_sel):
                if d == k:
                    combos.append((sub, tuple(cur_sel)))
                    return
                for o in cands[sub[d]]:
                    rec(d + 1, cur_sel + [o])
            rec(0, [])
        if not combos:
            return None
        M = np.tile(base, (len(combos), 1))
        for c, (sub, sel) in enumerate(combos):
            for j, o in zip(sub, sel):
                M[c, j] = o[0]
        p = model.predict(M)
        for c, (sub, sel) in enumerate(combos):
            if p[c] < thr:
                cost = sum(o[2] for o in sel)
                key = (cost, p[c])
                if best is None or key < best[0]:
                    best = (key, sub, sel, float(p[c]))
        return best

    allc = list(range(len(feats)))
    best = search(allc, 1)
    if best is None:
        imp = np.argsort(-model.feature_importances_)[:9]
        best = search([int(j) for j in imp], 2)
    if best is None:
        imp = np.argsort(-model.feature_importances_)[:6]
        best = search([int(j) for j in imp], 3)
    changes = {}
    newpred = None
    if best:
        _, sub, sel, newpred = best
        for j, o in zip(sub, sel):
            changes[header[feats[j]]] = o[1]
    old = {header[feats[j]]: (data[row][feats[j]].strip()) for j in range(len(feats)) if header[feats[j]] in changes}
    return thr, cur, base_pred, changes, old, newpred


def main():
    path = sys.argv[1]
    row = int(sys.argv[2].strip(",[]"))
    thr, cur, bp, changes, old, newpred = analyse(path, row)
    print(f"Riskiest quarter starts at RISKS- >= {thr:g}; row {row} has RISKS- = {cur if cur is not None else 'unknown'} (model estimate {bp:.3g}).")
    if changes:
        print("Smallest change found (random forest on inputs predicts risk below the cutoff):")
        for k, v in changes.items():
            print(f"  {k}: {old[k]} -> {v}")
        print(f"Predicted RISKS- after change: {newpred:.3g}")
    else:
        print("No change found that the model predicts would get this plan out of the riskiest quarter.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
