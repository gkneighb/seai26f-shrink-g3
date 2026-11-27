import sys, csv, json, itertools
import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def main(path, row_idx):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h[-1] in "+-"]
    ignore = [i for i, h in enumerate(header) if h.endswith("X")]
    inputs = [i for i in range(len(header)) if i not in goals and i not in ignore]
    risk_i = header.index("RISKS-")
    risk = np.array([float(r[risk_i]) for r in rows])
    cutoff = np.percentile(risk, 75)

    n = len(rows)
    X = np.zeros((n, len(inputs)))
    cats = {}
    for j, c in enumerate(inputs):
        if header[c][0].isupper():
            vals = []
            for r in rows:
                try:
                    vals.append(float(r[c]))
                except ValueError:
                    vals.append(np.nan)
            vals = np.array(vals)
            med = np.nanmedian(vals) if not np.all(np.isnan(vals)) else 0.0
            vals[np.isnan(vals)] = med
            X[:, j] = vals
        else:
            levels = sorted(set(r[c] for r in rows if r[c] != "?"))
            cats[j] = levels
            X[:, j] = [levels.index(r[c]) if r[c] in levels else 0 for r in rows]

    model = RandomForestRegressor(n_estimators=200, random_state=1, n_jobs=-1)
    model.fit(X, risk)

    base = X[row_idx].copy()
    pred0 = model.predict(base[None])[0]
    print(f"Row {row_idx}: RISKS- = {risk[row_idx]:.3f}; riskiest-quarter cutoff = {cutoff:.3f}; model estimate = {pred0:.3f}")

    rng = X.max(0) - X.min(0)
    rng[rng == 0] = 1
    cand = []
    for j in range(len(inputs)):
        u = np.unique(X[:, j])
        if len(u) > 12:
            u = np.unique(np.quantile(X[:, j], np.linspace(0, 1, 12)))
        u = [v for v in u if v != base[j]]
        cand.append(u)

    def cost(ch):
        return sum(abs(v - base[j]) / rng[j] for j, v in ch)

    best = None
    for k in (1, 2, 3):
        combos = []
        if k == 3:
            # greedy extension from best pairs
            break
        for cols in itertools.combinations(range(len(inputs)), k):
            for vals in itertools.product(*[cand[j] for j in cols]):
                combos.append(tuple(zip(cols, vals)))
        if not combos:
            continue
        M = np.tile(base, (len(combos), 1))
        for i, ch in enumerate(combos):
            for j, v in ch:
                M[i, j] = v
        p = model.predict(M)
        ok = [(cost(combos[i]), i) for i in range(len(combos)) if p[i] < cutoff]
        if ok:
            _, i = min(ok)
            best = (combos[i], p[i])
            break
    if best is None:
        # greedy fallback
        cur = base.copy()
        chosen = {}
        for _ in range(6):
            bestp, bj, bv = model.predict(cur[None])[0], None, None
            for j in range(len(inputs)):
                for v in cand[j]:
                    t = cur.copy()
                    t[j] = v
                    pp = model.predict(t[None])[0]
                    if pp < bestp:
                        bestp, bj, bv = pp, j, v
            if bj is None:
                break
            cur[bj] = bv
            chosen[bj] = bv
            if bestp < cutoff:
                break
        best = (tuple(chosen.items()), model.predict(cur[None])[0])

    changes = {}
    for j, v in best[0]:
        name = header[inputs[j]]
        if j in cats:
            changes[name] = cats[j][int(round(v))]
        else:
            changes[name] = float(v)
        print(f"Change {name}: {base[j]:g} -> {v:g}")
    print(f"Estimated RISKS- after change: {best[1]:.3f} (cutoff {cutoff:.3f})")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
