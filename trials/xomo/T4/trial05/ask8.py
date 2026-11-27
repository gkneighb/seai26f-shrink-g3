import sys, json, itertools
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from ask1 import load
from ask2 import tofloat, build_features
from ask6 import feature_map, cell


def candidates(header, rows, c):
    vals = [cell(rows, k, c) for k in range(len(rows))]
    good = [v for v in vals if v != "?"]
    if header[c][0].isupper():
        nums = sorted({tofloat(v) for v in good if tofloat(v) is not None})
        if len(nums) > 7:
            nums = sorted({float(x) for x in np.quantile(nums, np.linspace(0, 1, 7))})
        return nums
    return sorted(set(good))


def setval(x, header, rows, fmap, c, v, cats):
    x = x.copy()
    idxs = fmap[c]
    if header[c][0].isupper():
        x[idxs[0]] = v
    else:
        for i, cat in zip(idxs, cats[c]):
            x[i] = 1.0 if cat == v else 0.0
    return x


def analyse(path, row):
    header, rows = load(path)
    ri = header.index("RISKS-")
    risk = [tofloat(r[ri]) if ri < len(r) else None for r in rows]
    known = [k for k, v in enumerate(risk) if v is not None]
    thr = float(np.percentile([risk[k] for k in known], 75))
    X = build_features(header, rows)
    fmap = feature_map(header, rows)
    model = RandomForestRegressor(n_estimators=100, random_state=1, n_jobs=1)
    model.fit(X[known], [risk[k] for k in known])
    base = float(model.predict(X[row:row + 1])[0])
    cats = {c: sorted({r[c] for r in rows if c < len(r) and r[c] != "?"})
            for c in fmap if not header[c][0].isupper()}
    options = {}
    for c in fmap:
        cur = cell(rows, row, c)
        curf = tofloat(cur) if header[c][0].isupper() else None
        rng = None
        out = []
        if header[c][0].isupper():
            allv = [tofloat(cell(rows, k, c)) for k in range(len(rows))]
            allv = [v for v in allv if v is not None]
            rng = (max(allv) - min(allv)) or 1.0 if allv else 1.0
        for v in candidates(header, rows, c):
            if header[c][0].isupper():
                if curf is not None and v == curf:
                    continue
                cost = abs(v - curf) / rng if curf is not None else 1.0
            else:
                if v == cur:
                    continue
                cost = 1.0
            out.append((v, cost))
        if out:
            options[c] = out
    cols = list(options)
    best = None
    for size in (1, 2):
        combos = []
        for cs in itertools.combinations(cols, size):
            for vs in itertools.product(*[options[c] for c in cs]):
                combos.append((cs, vs))
        if not combos:
            continue
        M = []
        for cs, vs in combos:
            x = X[row].copy()
            for c, (v, _) in zip(cs, vs):
                x = setval(x, header, rows, fmap, c, v, cats)
            M.append(x)
        pred = model.predict(np.array(M))
        feas = [(sum(v[1] for v in vs), float(p), cs, vs)
                for (cs, vs), p in zip(combos, pred) if p < thr]
        if feas:
            feas.sort(key=lambda t: (t[0], t[1]))
            best = feas[0]
            break
    if best is None:
        # greedy
        x = X[row].copy()
        chosen = {}
        p = base
        for _ in range(len(cols)):
            bestm = None
            for c in cols:
                if c in chosen:
                    continue
                for v, cost in options[c]:
                    xx = setval(x, header, rows, fmap, c, v, cats)
                    pp = float(model.predict(xx[None])[0])
                    if bestm is None or pp < bestm[0]:
                        bestm = (pp, c, v, cost, xx)
            if bestm is None:
                break
            p, c, v, cost, x = bestm
            chosen[c] = (v, cost)
            if p < thr:
                break
        best = (sum(v[1] for v in chosen.values()), p, tuple(chosen),
                tuple(chosen.values()))
    return header, rows, risk, thr, base, best


def main():
    path = sys.argv[1]
    row = int(sys.argv[2])
    header, rows, risk, thr, base, best = analyse(path, row)
    print("Row %d has RISKS- %s; the riskiest quarter starts at RISKS- >= %.4f "
          "(model-predicted risk for this plan %.4f)." % (row, risk[row], thr, base))
    cost, pred, cs, vs = best
    changes = {}
    for c, (v, _) in zip(cs, vs):
        if isinstance(v, float) and v == int(v):
            v = int(v)
        changes[header[c]] = v
        print("  change %s from %s to %s" % (header[c], cell(rows, row, c), v))
    print("Predicted RISKS- after change: %.4f (%s the threshold %.4f)."
          % (pred, "below" if pred < thr else "not below", thr))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
