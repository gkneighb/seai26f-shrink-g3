import sys, csv, json, random
import numpy as np


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def build(header, rows):
    goal = header.index("Aws-theano-")
    ignore = [i for i, h in enumerate(header) if h.endswith("X")]
    feats = [i for i in range(len(header)) if i != goal and i not in ignore]
    y = []
    for r in rows:
        try:
            y.append(float(r[goal]))
        except Exception:
            y.append(float("nan"))
    X = np.full((len(rows), len(feats)), np.nan)
    for j, c in enumerate(feats):
        cats = {}
        for i, r in enumerate(rows):
            v = r[c].strip() if c < len(r) else "?"
            if v == "?" or v == "":
                continue
            try:
                X[i, j] = float(v)
            except Exception:
                X[i, j] = cats.setdefault(v, len(cats))
        col = X[:, j]
        m = np.nanmedian(col) if not np.all(np.isnan(col)) else 0.0
        col[np.isnan(col)] = m
    return X, np.array(y)


def pick(X, y, pool, budget=12, seed=0):
    from sklearn.ensemble import RandomForestRegressor
    rng = random.Random(seed)
    pool = list(pool)
    n0 = min(6, budget, len(pool))
    seen = rng.sample(pool, n0)
    if len(pool) > len(seen) and budget > n0:
        rest = [i for i in pool if i not in set(seen)]
        m = RandomForestRegressor(n_estimators=200, random_state=seed)
        m.fit(X[seen], y[seen])
        p = m.predict(X[rest])
        order = np.argsort(p)[: budget - n0]
        seen += [rest[i] for i in order]
    best = min(seen, key=lambda i: y[i])
    return best, seen


def main():
    header, rows = load(sys.argv[1])
    X, y = build(header, rows)
    valid = [i for i in range(len(rows)) if not np.isnan(y[i])]
    if len(sys.argv) > 2:
        sel = set()
        for a in sys.argv[2:]:
            for t in a.replace(",", " ").split():
                sel.add(int(t))
        pool = [i for i in valid if i in sel] or valid
    else:
        pool = valid
    p, seen = pick(X, y, pool)
    rr = random.Random(12345)
    rnd = rr.sample(pool, min(12, len(pool)))
    rbest = min(rnd, key=lambda i: y[i])
    tbest = min(pool, key=lambda i: y[i])
    vals = {"picker": y[p], "random": y[rbest], "best": y[tbest]}
    distinct = sorted(set(vals.values()))
    ranks = {k: distinct.index(v) for k, v in vals.items()}
    print(f"My picker (12 evaluated configs) chose row {p} with bill {y[p]:.6g}")
    print(f"Best of 12 random configs: row {rbest} with bill {y[rbest]:.6g}")
    print(f"Cheapest config ever seen: row {tbest} with bill {y[tbest]:.6g}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(p)}))


if __name__ == "__main__":
    main()
