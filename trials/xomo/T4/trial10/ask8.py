import sys, json
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from ask1 import load
from ask2 import feature_columns, build_features, to_float
from ask1 import goal_indices


def fmt(v):
    return str(int(v)) if float(v).is_integer() else repr(float(v))


def candidates(header, rows, i, cur):
    raw = [r[i].strip() for r in rows if i < len(r) and r[i].strip() != "?"]
    if header[i][0].isupper():
        vals = sorted(set(v for v in (to_float(x) for x in raw) if v is not None))
        if len(vals) > 25:
            vals = sorted(set(float(x) for x in np.quantile(vals, np.linspace(0, 1, 25))))
        return [fmt(v) for v in vals if to_float(cur) is None or v != to_float(cur)]
    return [c for c in sorted(set(raw)) if c != cur]


def cost(header, rows, i, old, new):
    if header[i][0].isupper():
        vs = [to_float(r[i]) for r in rows if i < len(r) and to_float(r[i]) is not None]
        span = (max(vs) - min(vs)) if vs else 1.0
        o, n = to_float(old), to_float(new)
        if o is None or span == 0:
            return 1.0
        return abs(n - o) / span
    return 1.0


def solve(path, target):
    header, rows = load(path)
    width = len(header)
    rows = [list(r) + ["?"] * (width - len(r)) for r in rows]
    gi = goal_indices(header)
    ri = header.index("RISKS-")
    cols = [c for c in feature_columns(header, gi) if header[c] != "DATA"]
    risks = {n: to_float(r[ri]) for n, r in enumerate(rows) if to_float(r[ri]) is not None}
    thr = float(np.quantile(list(risks.values()), 0.75))
    train = [n for n in risks if n != target]
    base = rows[target]

    def predict_many(variants):
        allrows = rows + [v for v in variants]
        X = build_features(header, allrows, cols)
        m = RandomForestRegressor(n_estimators=200, random_state=1, n_jobs=1)
        m.fit(X[train], [risks[n] for n in train])
        return m.predict(X[len(rows):]), m.predict(X[target:target + 1])[0]

    def variant(chg):
        v = list(base)
        for i, val in chg.items():
            v[i] = val
        return v

    # single changes
    singles = []
    for i in cols:
        for c in candidates(header, rows, i, base[i].strip()):
            singles.append(({i: c}, cost(header, rows, i, base[i].strip(), c)))
    preds, basepred = predict_many([variant(c) for c, _ in singles]) if singles else ([], None)
    ok = [(k, p) for (k, p) in zip(singles, preds) if p < thr]
    if ok:
        best = min(ok, key=lambda t: (t[0][1], t[1]))
        return header, risks.get(target), basepred, thr, best[0][0], best[1]
    # pairs among most promising columns
    order = sorted(range(len(singles)), key=lambda k: preds[k])
    topcols = []
    for k in order:
        c = list(singles[k][0])[0]
        if c not in topcols:
            topcols.append(c)
        if len(topcols) >= 6:
            break
    percol = {}
    for k, (chg, cs) in enumerate(singles):
        c = list(chg)[0]
        if c in topcols:
            percol.setdefault(c, []).append((chg, cs, preds[k]))
    pairs = []
    for a in range(len(topcols)):
        for b in range(a + 1, len(topcols)):
            la = sorted(percol[topcols[a]], key=lambda t: t[2])[:6]
            lb = sorted(percol[topcols[b]], key=lambda t: t[2])[:6]
            for ca, sa, _ in la:
                for cb, sb, _ in lb:
                    d = dict(ca)
                    d.update(cb)
                    pairs.append((d, sa + sb))
    if pairs:
        pp, _ = predict_many([variant(c) for c, _ in pairs])
        ok = [(k, p) for k, p in zip(pairs, pp) if p < thr]
        if ok:
            best = min(ok, key=lambda t: (t[0][1], t[1]))
            return header, risks.get(target), basepred, thr, best[0][0], best[1]
        k = int(np.argmin(pp))
        return header, risks.get(target), basepred, thr, pairs[k][0], pp[k]
    return header, risks.get(target), basepred, thr, {}, basepred


def main():
    path = sys.argv[1]
    target = int(sys.argv[2])
    header, actual, basepred, thr, chg, newpred = solve(path, target)
    print(f"Riskiest quarter threshold: RISKS- >= {thr:.4g}. Row {target} actual RISKS- = {actual}, "
          f"model estimate = {basepred:.4g}.")
    if chg:
        out = {}
        for i, v in chg.items():
            f = to_float(v)
            out[header[i]] = f if (f is not None and header[i][0].isupper()) else v
            print(f"Change {header[i]} to {v}")
        print(f"Estimated RISKS- after change: {newpred:.4g} (below threshold {thr:.4g}: {newpred < thr})")
    else:
        out = {}
        print("No change found.")
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main()
