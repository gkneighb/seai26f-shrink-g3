import sys, csv, json
import numpy as np
from itertools import combinations
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def roles(header):
    inputs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        elif h != "DATA":
            inputs.append(i)
    return inputs, goals


def build(header, rows, inputs):
    cols, info = [], {}
    for i in inputs:
        raw = [r[i].strip() if i < len(r) else "?" for r in rows]
        if header[i][0].isupper():
            vals = []
            for v in raw:
                try:
                    vals.append(float(v))
                except ValueError:
                    vals.append(np.nan)
            a = np.array(vals)
            med = np.nanmedian(a) if not np.all(np.isnan(a)) else 0.0
            a = np.where(np.isnan(a), med, a)
            info[i] = ("num", None)
        else:
            cats = sorted(set(v for v in raw if v != "?"))
            m = {c: k for k, c in enumerate(cats)}
            a = np.array([m.get(v, -1) for v in raw], float)
            info[i] = ("sym", cats)
        cols.append(a)
    return np.column_stack(cols), info


def main():
    path = sys.argv[1]
    idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    inputs, goals = roles(header)
    X, info = build(header, rows, inputs)
    rcol = header.index("RISKS-")
    y = []
    for r in rows:
        try:
            y.append(float(r[rcol]))
        except ValueError:
            y.append(np.nan)
    y = np.array(y)
    ok = ~np.isnan(y)
    thr = np.quantile(y[ok], 0.75)
    model = RandomForestRegressor(n_estimators=150, random_state=1, n_jobs=-1)
    model.fit(X[ok], y[ok])
    base = X[idx].copy()
    cur = model.predict([base])[0]
    names = [header[i] for i in inputs]
    rng = X.max(0) - X.min(0)
    rng[rng == 0] = 1
    cand = []
    for j in range(len(inputs)):
        vs = np.unique(X[:, j])
        vs = vs[vs != base[j]]
        cand.append(vs)

    def cost(x):
        return float(np.sum(np.abs(x - base) / rng))

    def evaluate(xs):
        xs = np.array(xs)
        return model.predict(xs)

    best = None
    # single, then pairs
    for k in (1, 2):
        xs = []
        for combo in combinations(range(len(inputs)), k):
            lists = [cand[j] for j in combo]
            if any(len(l) == 0 for l in lists):
                continue
            grids = np.meshgrid(*lists, indexing="ij")
            for vals in zip(*[g.ravel() for g in grids]):
                x = base.copy()
                for j, v in zip(combo, vals):
                    x[j] = v
                xs.append(x)
        if not xs:
            continue
        pr = evaluate(xs)
        good = [(cost(x), p, x) for x, p in zip(xs, pr) if p < thr]
        if good:
            best = min(good, key=lambda t: (t[0], t[1]))
            break
    if best is None:
        # greedy fallback
        x = base.copy()
        for _ in range(len(inputs)):
            opts = []
            for j in range(len(inputs)):
                for v in cand[j]:
                    z = x.copy()
                    z[j] = v
                    opts.append(z)
            pr = evaluate(opts)
            b = int(np.argmin(pr))
            x = opts[b]
            if pr[b] < thr:
                break
        best = (cost(x), model.predict([x])[0], x)

    _, newp, x = best
    changes = {}
    print(f"Row {idx}: predicted RISKS- {cur:.2f}; riskiest-quarter threshold {thr:.2f}")
    for j, i in enumerate(inputs):
        if x[j] != base[j]:
            kind, cats = info[i]
            if kind == "num":
                nv = float(x[j])
                nv = int(nv) if nv == int(nv) else nv
                old = base[j]
                old = int(old) if old == int(old) else old
            else:
                nv = cats[int(x[j])]
                old = cats[int(base[j])] if base[j] >= 0 else "?"
            changes[names[j]] = nv
            print(f"Change {names[j]}: {old} -> {nv}")
    print(f"Predicted RISKS- after change: {newp:.2f} ({'below' if newp < thr else 'not below'} threshold)")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
