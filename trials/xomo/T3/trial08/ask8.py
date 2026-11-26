import sys, csv, json, itertools
import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def main(path, idx):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h[-1] in "+-"]
    ignore = {i for i, h in enumerate(header) if h[-1] == "X"}
    inputs = [i for i, h in enumerate(header) if i not in goals and i not in ignore]
    ri = header.index("RISKS-")
    isnum = {i: header[i][0].isupper() for i in inputs}

    cats = {}
    X = np.full((len(rows), len(inputs)), np.nan)
    for j, c in enumerate(inputs):
        if isnum[c]:
            for k, row in enumerate(rows):
                v = row[c].strip()
                if v != "?" and v != "":
                    try:
                        X[k, j] = float(v)
                    except ValueError:
                        pass
        else:
            m = {}
            for k, row in enumerate(rows):
                v = row[c].strip()
                if v != "?" and v != "":
                    X[k, j] = m.setdefault(v, len(m))
            cats[c] = m
    med = np.nanmedian(np.where(np.isnan(X), np.nan, X), axis=0)
    med = np.where(np.isnan(med), 0, med)
    for j in range(X.shape[1]):
        X[np.isnan(X[:, j]), j] = med[j]

    y = np.array([float(r[ri]) if r[ri].strip() not in ("?", "") else np.nan for r in rows])
    ok = ~np.isnan(y)
    thr = np.quantile(y[ok], 0.75)
    model = RandomForestRegressor(n_estimators=200, random_state=0, min_samples_leaf=2, n_jobs=-1)
    model.fit(X[ok], y[ok])

    base = X[idx].copy()
    base_pred = model.predict(base[None])[0]
    print(f"Row {idx}: actual RISKS- = {y[idx]}, model-predicted = {base_pred:.3f}; "
          f"riskiest-quarter threshold = {thr:.3f}")

    rng = X.max(0) - X.min(0)
    rng[rng == 0] = 1
    cands = []
    for j in range(len(inputs)):
        u = np.unique(X[:, j])
        if len(u) > 15:
            u = np.unique(np.quantile(X[:, j], np.linspace(0, 1, 15)))
        cands.append([v for v in u if v != base[j]])

    def evalset(assign):
        Z = np.tile(base, (len(assign), 1))
        for n, a in enumerate(assign):
            for j, v in a:
                Z[n, j] = v
        return model.predict(Z)

    def cost(a):
        return sum(abs(v - base[j]) / rng[j] for j, v in a)

    best = None
    bestany = (base_pred, [])
    singles = []
    for j in range(len(inputs)):
        if not cands[j]:
            continue
        assigns = [[(j, v)] for v in cands[j]]
        p = evalset(assigns)
        for a, pv in zip(assigns, p):
            singles.append((pv, a))
            if pv < thr and (best is None or cost(a) < cost(best[1])):
                best = (pv, a)
            if pv < bestany[0]:
                bestany = (pv, a)
    size = 1
    if best is None:
        # best single-column effect per column
        bycol = {}
        for pv, a in singles:
            j = a[0][0]
            if j not in bycol or pv < bycol[j][0]:
                bycol[j] = (pv, a)
        top = sorted(bycol, key=lambda j: bycol[j][0])[:8]
        for size in (2, 3):
            found = None
            for combo in itertools.combinations(top, size):
                lists = [[(j, v) for v in cands[j]] for j in combo]
                assigns = [list(t) for t in itertools.product(*lists)]
                p = evalset(assigns)
                for a, pv in zip(assigns, p):
                    if pv < bestany[0]:
                        bestany = (pv, a)
                    if pv < thr and (found is None or cost(a) < cost(found[1])):
                        found = (pv, a)
            if found:
                best = found
                break
    if best is None:
        best = bestany
        print("No change found that leaves the riskiest quarter; showing the best reduction found.")

    changes = {}
    for j, v in best[1]:
        c = inputs[j]
        name = header[c]
        if isnum[c]:
            val = float(v)
            if val == int(val):
                val = int(val)
        else:
            inv = {n: k for k, n in cats[c].items()}
            val = inv[int(v)]
        changes[name] = val
        print(f"Change {name}: {rows[idx][c]} -> {val}")
    print(f"Predicted RISKS- after change: {best[0]:.3f} (threshold {thr:.3f})")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
