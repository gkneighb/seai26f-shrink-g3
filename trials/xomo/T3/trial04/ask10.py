import sys
import csv
import json
import random


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    return header, rows[1:]


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def prepare(header, body, only=None):
    goals = [i for i, h in enumerate(header) if h.endswith("-")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    idx = list(range(len(body)))
    if only:
        idx = [i for i in only if 0 <= i < len(body)]
    pool = []
    for i in idx:
        r = body[i]
        g = [num(r[j]) if j < len(r) else None for j in goals]
        if any(v is None for v in g):
            continue
        x = [num(r[j]) if j < len(r) else None for j in feats]
        pool.append((i, x, g))
    return goals, feats, pool


def scores(pool, ngoals):
    lo = [min(p[2][k] for p in pool) for k in range(ngoals)]
    hi = [max(p[2][k] for p in pool) for k in range(ngoals)]
    out = []
    for _, _, g in pool:
        s = 0.0
        for k in range(ngoals):
            span = hi[k] - lo[k]
            n = (g[k] - lo[k]) / span if span > 0 else 0.0
            s += n * n
        out.append((s / ngoals) ** 0.5)
    return out


def smart_pick(pool, sc, budget, rng):
    n = len(pool)
    if n <= budget:
        return min(range(n), key=lambda i: sc[i])
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    X = np.array([[np.nan if v is None else v for v in p[1]] for p in pool], float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X)
    first = budget // 2
    seen = rng.sample(range(n), first)
    model = RandomForestRegressor(n_estimators=100, random_state=1)
    model.fit(X[seen], [sc[i] for i in seen])
    pred = model.predict(X)
    order = sorted(range(n), key=lambda i: pred[i])
    seen_set = set(seen)
    extra = []
    for i in order:
        if i not in seen_set:
            extra.append(i)
        if len(extra) == budget - first:
            break
    looked = seen + extra
    return min(looked, key=lambda i: sc[i])


def rank_of(values, eps):
    ranks = {}
    for k, v in values.items():
        ranks[k] = sum(1 for w in values.values() if w < v - eps)
    return ranks


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, body = load(sys.argv[1])
    only = None
    if len(sys.argv) > 2:
        try:
            only = [int(a) for a in sys.argv[2:]]
        except ValueError:
            only = None
    goals, feats, pool = prepare(header, body, only)
    if not pool:
        print("no usable rows")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": -1}))
        return
    sc = scores(pool, len(goals))
    rng = random.Random(2024)
    budget = 12

    p = smart_pick(pool, sc, budget, rng)
    rs = rng.sample(range(len(pool)), min(budget, len(pool)))
    r = min(rs, key=lambda i: sc[i])
    b = min(range(len(pool)), key=lambda i: sc[i])

    vals = {"picker": sc[p], "random": sc[r], "best": sc[b]}
    eps = 0.01 * (max(sc) - min(sc)) if max(sc) > min(sc) else 1e-9
    ranks = rank_of(vals, eps)

    print("Score = distance to ideal over normalised goals %s (0 is best)"
          % [header[j] for j in goals])
    print("Rows considered: %d" % len(pool))
    for name, i in (("picker (12 looks, surrogate-guided)", p),
                    ("random (best of 12 random rows)", r),
                    ("best row in whole set", b)):
        print("%-38s row %-6d score %.4f  goals %s"
              % (name, pool[i][0], sc[i], pool[i][2]))
    print("Median score of all rows: %.4f" % sorted(sc)[len(sc) // 2])
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pool[p][0]}))


if __name__ == "__main__":
    main()
