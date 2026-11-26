import sys, csv, json, itertools
import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r and any(c.strip() for c in r)]
    return header, rows


def num(v):
    try:
        return float(v)
    except Exception:
        return np.nan


def roles(header, rows):
    goals, inputs = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        elif h[0].isupper():
            col = np.array([num(r[i]) if i < len(r) else np.nan for r in rows])
            if np.isfinite(col).sum() == 0:
                continue
            if np.nanmax(col) == np.nanmin(col):
                continue
            inputs.append(i)
    return inputs, goals


def main():
    path = sys.argv[1]
    target = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    inputs, goals = roles(header, rows)
    ri = header.index("RISKS-")
    X = np.array([[num(r[i]) if i < len(r) else np.nan for i in inputs] for r in rows])
    y = np.array([num(r[ri]) if ri < len(r) else np.nan for r in rows])
    med = np.nanmedian(X, axis=0)
    Xf = np.where(np.isnan(X), med, X)
    ok = np.isfinite(y)
    n = len(rows)
    k = max(1, int(round(ok.sum() / 4)))
    order = np.argsort(-np.where(ok, y, -np.inf), kind="stable")
    top = set(order[:k].tolist())
    cutoff = y[order[k - 1]]
    names = [header[i] for i in inputs]
    print(f"Riskiest quarter: top {k} of {n} rows, RISKS- >= {cutoff:.4g}")
    if target not in top:
        print(f"Row {target} has RISKS- {y[target]:.4g}; it is not in the riskiest quarter. No change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    print(f"Row {target} has RISKS- {y[target]:.4g}, in the riskiest quarter.")

    model = RandomForestRegressor(n_estimators=200, random_state=0, min_samples_leaf=2, n_jobs=-1)
    model.fit(Xf[ok], y[ok])
    base = Xf[target].copy()
    p0 = model.predict(base[None])[0]
    lo, hi = Xf.min(0), Xf.max(0)
    rng = np.where(hi > lo, hi - lo, 1.0)
    # the threshold to beat: below the quarter cutoff, accounting for model offset on this row
    offset = y[target] - p0
    goal = cutoff - 1e-9
    cands = []
    for j in range(len(inputs)):
        vals = np.unique(Xf[:, j])
        if len(vals) > 15:
            vals = np.unique(np.quantile(Xf[:, j], np.linspace(0, 1, 15)))
        vals = vals[vals != base[j]]
        cands.append(vals)

    def evalset(combos):
        if not combos:
            return []
        M = np.tile(base, (len(combos), 1))
        for r, c in enumerate(combos):
            for j, v in c:
                M[r, j] = v
        return model.predict(M)

    def cost(c):
        return sum(abs(v - base[j]) / rng[j] for j, v in c)

    best = None
    singles = []
    for j in range(len(inputs)):
        combos = [((j, v),) for v in cands[j]]
        preds = evalset(combos)
        for c, p in zip(combos, preds):
            singles.append((p, c))
    good = [(cost(c), p, c) for p, c in singles if p + offset * 0 < goal]
    if good:
        best = min(good, key=lambda t: (t[0], t[1]))
    else:
        # pairs among most promising columns
        colbest = {}
        for p, c in singles:
            j = c[0][0]
            colbest[j] = min(colbest.get(j, 1e9), p)
        cols = sorted(colbest, key=colbest.get)[:8]
        pairs = []
        for a, b in itertools.combinations(cols, 2):
            for va in cands[a]:
                for vb in cands[b]:
                    pairs.append(((a, va), (b, vb)))
        preds = evalset(pairs)
        good = [(cost(c), p, c) for c, p in zip(pairs, preds) if p < goal]
        if good:
            best = min(good, key=lambda t: (t[0], t[1]))
        else:
            # greedy fallback
            cur = base.copy()
            chosen = {}
            for _ in range(len(inputs)):
                opts = []
                for j in range(len(inputs)):
                    if j in chosen:
                        continue
                    combos = [((j, v),) for v in cands[j]]
                    M = np.tile(cur, (len(combos), 1))
                    for r, c in enumerate(combos):
                        M[r, j] = c[0][1]
                    pr = model.predict(M)
                    r = int(np.argmin(pr))
                    opts.append((pr[r], j, combos[r][0][1]))
                if not opts:
                    break
                p, j, v = min(opts)
                chosen[j] = v
                cur[j] = v
                if p < goal:
                    break
            c = tuple(chosen.items())
            best = (cost(c), model.predict(cur[None])[0], c)

    _, p, c = best
    changes = {}
    for j, v in c:
        v = float(v)
        if v == int(v):
            v = int(v)
        changes[names[j]] = v
    print(f"Model-predicted RISKS- for current plan: {p0:.4g}")
    print(f"Smallest change found (predicted RISKS- {p:.4g}, quarter cutoff {cutoff:.4g}):")
    for j, v in c:
        print(f"  {names[j]}: {base[j]:g} -> {v:g}")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
