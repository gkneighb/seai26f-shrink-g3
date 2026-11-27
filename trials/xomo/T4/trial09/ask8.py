import sys
import json
import itertools
import numpy as np
from ask1 import load
from ask2 import build_features, to_float, is_missing


def num(v):
    f = float(v)
    return int(f) if f == int(f) else f


def run(path, row):
    from sklearn.ensemble import RandomForestRegressor
    header, rows = load(path)
    ri = header.index("RISKS-")
    goals = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    feat_idx = [i for i, h in enumerate(header)
                if i not in goals and not h.endswith("X")]
    rows = [list(r) + ["?"] * (len(header) - len(r)) for r in rows]
    risk = [to_float(r[ri]) if not is_missing(r[ri]) else None for r in rows]
    known = [v for v in risk if v is not None]
    cut = float(np.quantile(known, 0.75))
    train = [k for k, v in enumerate(risk) if v is not None]
    y = np.array([risk[k] for k in train])

    X = build_features(header, rows, feat_idx)
    model = RandomForestRegressor(n_estimators=200, random_state=1)
    model.fit(X[train], y)
    base = float(model.predict(X[[row]])[0])
    actual = risk[row]
    cur = actual if actual is not None else base
    print(f"Riskiest-quarter cut (75th percentile of RISKS-) = {cut:.4g}; "
          f"row {row} has RISKS- {cur:.4g} (model estimate {base:.4g}).")

    # candidate values per changeable column
    cands = {}
    spans = {}
    for i in feat_idx:
        h = header[i]
        if h == "DATA":
            continue
        raw = [r[i] for r in rows if not is_missing(r[i])]
        if h[0].isupper():
            vs = sorted({to_float(v) for v in raw if to_float(v) is not None})
            if not vs:
                continue
            if len(vs) > 12:
                vs = sorted({float(np.quantile(vs, q)) for q in np.linspace(0, 1, 13)})
            spans[i] = (vs[-1] - vs[0]) or 1.0
        else:
            vs = sorted(set(raw))
        c = rows[row][i]
        curv = to_float(c) if h[0].isupper() else c
        vs = [v for v in vs if v != curv]
        if vs:
            cands[i] = vs

    def cost(i, v):
        c = rows[row][i]
        if header[i][0].isupper():
            o = to_float(c) if not is_missing(c) else None
            if o is None:
                return 1.0
            return abs(v - o) / spans[i]
        return 1.0

    def fmt(i, v):
        return num(v) if header[i][0].isupper() else v

    def evaluate(combos):
        mod = []
        for combo in combos:
            r = list(rows[row])
            for i, v in combo:
                r[i] = str(v)
            mod.append(r)
        Xa = build_features(header, rows + mod, feat_idx)
        return model.predict(Xa[len(rows):])

    target = cut - 1e-9
    singles = [((i, v),) for i in cands for v in cands[i]]
    best = None
    if singles:
        preds = evaluate(singles)
        colbest = {}
        for combo, p in zip(singles, preds):
            i = combo[0][0]
            colbest[i] = min(colbest.get(i, 1e9), p)
            if p < target:
                c = cost(*combo[0])
                if best is None or (c, p) < (best[0], best[1]):
                    best = (c, float(p), combo)
        order = sorted(colbest, key=lambda i: colbest[i])
        for r, ncol in ((2, 8), (3, 6)):
            if best is not None:
                break
            cols = order[:ncol]
            combos = []
            for cs in itertools.combinations(cols, r):
                for vals in itertools.product(*[cands[i] for i in cs]):
                    combos.append(tuple(zip(cs, vals)))
            if not combos:
                continue
            preds = evaluate(combos)
            for combo, p in zip(combos, preds):
                if p < target:
                    c = sum(cost(i, v) for i, v in combo)
                    if best is None or (c, p) < (best[0], best[1]):
                        best = (c, float(p), combo)

    changes = {}
    if best is None:
        print("No small change found that the model predicts gets this plan out of the riskiest quarter.")
    else:
        c, p, combo = best
        print("Smallest change found (model-predicted RISKS- after change "
              f"{p:.4g}, below cut {cut:.4g}):")
        for i, v in combo:
            changes[header[i]] = fmt(i, v)
            print(f"  {header[i]}: {rows[row][i]} -> {fmt(i, v)}")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
