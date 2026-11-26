import sys
import csv
import json
import itertools
import numpy as np
from sklearn.ensemble import RandomForestRegressor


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


def main(path, idx):
    header, rows = load(path)
    goal = "Aws-theano-"
    gi = header.index(goal)
    inputs = [i for i, h in enumerate(header)
              if i != gi and not h.endswith("X")]
    y_all = [tofloat(r[gi]) if r[gi].strip() != "?" else None for r in rows]
    valid = [v for v in y_all if v is not None]
    median = float(np.median(valid))

    # encode inputs
    enc = []
    for i in inputs:
        vals = [r[i].strip() for r in rows]
        nums = [tofloat(v) if v != "?" else None for v in vals]
        if all(n is not None for n in nums):
            enc.append(("num", None, nums))
        else:
            cats = {}
            for v in vals:
                cats.setdefault(v, len(cats))
            enc.append(("cat", cats, [float(cats[v]) for v in vals]))
    X = np.array(enc_col for enc_col in [])  # placeholder to keep structure simple
    X = np.array([[e[2][k] for e in enc] for k in range(len(rows))], dtype=float)
    mask = np.array([v is not None for v in y_all])
    y = np.array([v if v is not None else 0.0 for v in y_all])
    model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1,
                                  min_samples_leaf=1)
    model.fit(X[mask], y[mask])

    base = X[idx].copy()
    actual = y_all[idx]
    pred0 = float(model.predict(base.reshape(1, -1))[0])
    print(f"Median {goal}: {median:.4f}")
    print(f"Row {idx}: actual {actual}, model prediction {pred0:.4f}")
    if actual is not None and actual < median:
        print("This row is already below the typical cost; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    ranges = X.max(axis=0) - X.min(axis=0)
    ranges[ranges == 0] = 1.0

    def cands(j, k):
        u = np.unique(X[:, j])
        u = u[u != base[j]]
        if len(u) > k:
            q = np.quantile(u, np.linspace(0, 1, k))
            u = np.unique([u[np.abs(u - v).argmin()] for v in q])
        return u

    def search(nmax, k):
        best = None
        cl = [cands(j, k) for j in range(len(inputs))]
        for combo in itertools.combinations(range(len(inputs)), nmax):
            grids = [cl[j] for j in combo]
            if any(len(g) == 0 for g in grids):
                continue
            prod = np.array(list(itertools.product(*grids)))
            M = np.tile(base, (len(prod), 1))
            for c, j in enumerate(combo):
                M[:, j] = prod[:, c]
            p = model.predict(M)
            dist = sum(np.abs(prod[:, c] - base[j]) / ranges[j]
                       for c, j in enumerate(combo))
            ok = np.where(p < median)[0]
            if len(ok):
                t = ok[np.argmin(dist[ok])]
                if best is None or dist[t] < best[0]:
                    best = (dist[t], combo, prod[t], p[t])
        return best

    best = None
    for nmax, k in ((1, 40), (2, 15), (3, 6)):
        best = search(nmax, k)
        if best:
            break

    if not best:
        print("No small change found that brings the predicted cost under the median.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    _, combo, vals, p = best
    changes = {}
    for c, j in enumerate(combo):
        name = header[inputs[j]]
        kind, cats, _ = enc[j]
        v = vals[c]
        if kind == "cat":
            inv = {n: s for s, n in cats.items()}
            out = inv[int(v)]
        else:
            out = int(v) if float(v).is_integer() else float(v)
        old = rows[idx][inputs[j]]
        print(f"Change {name}: {old} -> {out}")
        changes[name] = out
    print(f"Predicted cost after change: {p:.4f} (median {median:.4f})")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
