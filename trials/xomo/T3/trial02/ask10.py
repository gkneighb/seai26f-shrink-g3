import sys
import csv
import json
import random


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    return header, rows


def to_num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def prepare(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X")]
    return goals, feats


def build_features(header, rows, feats):
    cols = []
    for j in feats:
        raw = [r[j].strip() if j < len(r) else "?" for r in rows]
        nums = [to_num(v) if v != "?" else None for v in raw]
        if header[j][0].isupper() and all(n is not None for n, v in zip(nums, raw) if v != "?"):
            vals = [n for n in nums if n is not None]
            med = sorted(vals)[len(vals) // 2] if vals else 0.0
            cols.append([n if n is not None else med for n in nums])
        else:
            cats = {}
            col = []
            for v in raw:
                col.append(float(cats.setdefault(v, len(cats))))
            cols.append(col)
    return [[c[i] for c in cols] for i in range(len(rows))]


def scores(header, rows, goals, idxs):
    vals = {}
    for i in idxs:
        g = []
        ok = True
        for j in goals:
            v = to_num(rows[i][j].strip()) if j < len(rows[i]) else None
            if v is None:
                ok = False
                break
            g.append(v)
        if ok:
            vals[i] = g
    if not vals:
        return {}
    k = len(goals)
    lo = [min(v[c] for v in vals.values()) for c in range(k)]
    hi = [max(v[c] for v in vals.values()) for c in range(k)]
    out = {}
    for i, v in vals.items():
        tot = 0.0
        for c in range(k):
            n = (v[c] - lo[c]) / (hi[c] - lo[c]) if hi[c] > lo[c] else 0.0
            if header[goals[c]].endswith("+"):
                n = 1 - n
            tot += n * n
        out[i] = (tot / k) ** 0.5
    return out


def picker(X, sc, cand, budget=12, seed=1):
    rng = random.Random(seed)
    cand = list(cand)
    seen = {}
    first = rng.sample(cand, min(6, len(cand)))
    for i in first:
        seen[i] = sc[i]
    try:
        from sklearn.ensemble import RandomForestRegressor
        use_model = True
    except Exception:
        use_model = False
    while len(seen) < min(budget, len(cand)):
        rest = [i for i in cand if i not in seen]
        if use_model:
            m = RandomForestRegressor(n_estimators=50, random_state=0)
            ids = list(seen)
            m.fit([X[i] for i in ids], [seen[i] for i in ids])
            pred = m.predict([X[i] for i in rest])
            nxt = rest[min(range(len(rest)), key=lambda t: pred[t])]
        else:
            nxt = rng.choice(rest)
        seen[nxt] = sc[nxt]
    return min(seen, key=lambda i: seen[i]), seen


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals, feats = prepare(header, rows)
    allidx = list(range(len(rows)))
    if len(sys.argv) > 2:
        try:
            sel = [int(a) for a in sys.argv[2:]]
            allidx = [i for i in sel if 0 <= i < len(rows)]
        except ValueError:
            pass
    sc = scores(header, rows, goals, allidx)
    cand = [i for i in allidx if i in sc]
    X = build_features(header, rows, feats)

    pick, seen = picker(X, sc, cand)
    rng = random.Random(12345)
    rsample = rng.sample(cand, min(12, len(cand)))
    rbest = min(rsample, key=lambda i: sc[i])
    best = min(cand, key=lambda i: sc[i])

    vals = {"picker": sc[pick], "random": sc[rbest], "best": sc[best]}
    eps = 1e-9
    ranks = {}
    for k, v in vals.items():
        ranks[k] = len({round(o, 9) for o in vals.values() if o < v - eps})

    print("Score = normalised distance to ideal over goals (0 is best, lower is better)")
    print("Rows considered:", len(cand))
    print(f"Picker (looked at {len(seen)} rows): row {pick}, score {vals['picker']:.4f}")
    print(f"Random 12 (best of them): row {rbest}, score {vals['random']:.4f}")
    print(f"Best in whole set: row {best}, score {vals['best']:.4f}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
