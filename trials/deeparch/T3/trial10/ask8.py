import sys, csv, json, itertools
import numpy as np
from sklearn.ensemble import RandomForestRegressor

GOAL = "Aws-theano-"


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def tofloat(s):
    try:
        return float(s)
    except Exception:
        return None


def build(header, rows):
    gi = header.index(GOAL)
    inputs = [i for i, h in enumerate(header) if i != gi and not h.endswith("X")]
    cols = {}
    for i in inputs:
        raw = [r[i].strip() if i < len(r) else "?" for r in rows]
        known = [v for v in raw if v != "?" and v != ""]
        numeric = all(tofloat(v) is not None for v in known)
        if numeric:
            vals = np.array([tofloat(v) if v not in ("?", "") else np.nan for v in raw])
            med = np.nanmedian(vals) if np.any(~np.isnan(vals)) else 0.0
            vals = np.where(np.isnan(vals), med, vals)
            cols[i] = ("num", vals, None)
        else:
            cats = sorted(set(known))
            mp = {c: k for k, c in enumerate(cats)}
            mode = max(cats, key=lambda c: known.count(c)) if cats else ""
            vals = np.array([mp[v] if v in mp else mp.get(mode, 0) for v in raw], float)
            cols[i] = ("cat", vals, cats)
    y = np.array([tofloat(r[gi]) if gi < len(r) and tofloat(r[gi]) is not None else np.nan for r in rows])
    return inputs, cols, y


def fmt(kind, cats, v):
    if kind == "cat":
        return cats[int(v)]
    if abs(v - round(v)) < 1e-9:
        return int(round(v))
    return float(v)


def main():
    path = sys.argv[1]
    qrow = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    inputs, cols, y = build(header, rows)
    X = np.column_stack([cols[i][1] for i in inputs])
    ok = ~np.isnan(y)
    med = float(np.median(y[ok]))
    cur = X[qrow].copy()
    actual = y[qrow]
    model = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=0, n_jobs=-1)
    model.fit(X[ok], y[ok])
    pcur = float(model.predict(cur[None])[0])
    print(f"Row {qrow}: actual bill {actual}, model estimate {pcur:.4g}, typical (median) {med:.4g}")
    if not np.isnan(actual) and actual < med:
        print("This config is already below the typical bill; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    names = [header[i] for i in inputs]
    ranges = []
    cands = []
    for j, i in enumerate(inputs):
        kind, vals, cats = cols[i]
        u = np.unique(vals)
        rng = (u.max() - u.min()) or 1.0
        ranges.append(rng)
        if len(u) > 8:
            u = np.unique(np.quantile(vals, np.linspace(0, 1, 8)))
            u = np.unique(np.concatenate([u, [u[0]]]))
        cands.append([v for v in u if v != cur[j]])

    def dist(j, v):
        kind = cols[inputs[j]][0]
        return 1.0 if kind == "cat" else abs(v - cur[j]) / ranges[j]

    best = None
    for k in (1, 2, 3):
        found = []
        for combo in itertools.combinations(range(len(inputs)), k):
            grids = list(itertools.product(*[cands[j] for j in combo]))
            if not grids:
                continue
            M = np.tile(cur, (len(grids), 1))
            for a, j in enumerate(combo):
                M[:, j] = [g[a] for g in grids]
            p = model.predict(M)
            for idx in np.where(p < med)[0]:
                d = sum(dist(j, grids[idx][a]) for a, j in enumerate(combo))
                found.append((d, p[idx], combo, grids[idx]))
        if found:
            found.sort(key=lambda t: (t[0], t[1]))
            best = found[0]
            break
    changes = {}
    if best is None:
        print("No small change found that brings the estimated bill under typical.")
    else:
        d, p, combo, vals = best
        for a, j in enumerate(combo):
            kind, _, cats = cols[inputs[j]]
            changes[names[j]] = fmt(kind, cats, vals[a])
            print(f"Change {names[j]}: {fmt(kind, cats, cur[j])} -> {changes[names[j]]}")
        print(f"Estimated bill after change: {p:.4g} (typical {med:.4g})")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
