import sys
import csv
import json
import math
import random


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r and any(c.strip() for c in r)]
    return header, rows


def num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def scores(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    cols = {}
    for i in goals:
        vals = [num(r[i]) if i < len(r) else None for r in rows]
        known = [v for v in vals if v is not None]
        cols[i] = (vals, min(known), max(known))
    sc = []
    for k in range(len(rows)):
        tot = 0.0
        ok = True
        for i in goals:
            vals, lo, hi = cols[i]
            v = vals[k]
            if v is None:
                ok = False
                break
            n = (v - lo) / (hi - lo) if hi > lo else 0.0
            if header[i].endswith("+"):
                n = 1 - n
            tot += n * n
        sc.append(math.sqrt(tot / len(goals)) if ok and goals else float("inf"))
    return sc


def inputs(header, rows):
    idx = [i for i, h in enumerate(header)
           if not (h.endswith("-") or h.endswith("+") or h.endswith("X")) and h[:1].isupper()]
    data = []
    for r in rows:
        data.append([num(r[i]) if i < len(r) else None for i in idx])
    cols = list(zip(*data))
    rng = []
    for c in cols:
        kn = [v for v in c if v is not None]
        rng.append((min(kn), max(kn)) if kn else (0, 1))
    out = []
    for d in data:
        v = []
        for x, (lo, hi) in zip(d, rng):
            v.append(0.5 if x is None or hi == lo else (x - lo) / (hi - lo))
        out.append(v)
    return out


def farthest_first(X, k, rnd):
    n = len(X)
    chosen = [rnd.randrange(n)]
    dist = [sum((a - b) ** 2 for a, b in zip(X[i], X[chosen[0]])) for i in range(n)]
    while len(chosen) < min(k, n):
        j = max(range(n), key=lambda i: dist[i])
        chosen.append(j)
        for i in range(n):
            d = sum((a - b) ** 2 for a, b in zip(X[i], X[j]))
            if d < dist[i]:
                dist[i] = d
    return chosen


def main():
    path = sys.argv[1]
    header, rows = load(path)
    n = len(rows)
    sc = scores(header, rows)
    rnd = random.Random(1)

    given = []
    for a in sys.argv[2:]:
        try:
            r = int(a)
            if 0 <= r < n:
                given.append(r)
        except ValueError:
            pass
    if given:
        looked = given[:12]
    else:
        looked = farthest_first(inputs(header, rows), 12, rnd)
    pick = min(looked, key=lambda i: sc[i])

    rand_rows = rnd.sample(range(n), min(12, n))
    rand_pick = min(rand_rows, key=lambda i: sc[i])
    best = min(range(n), key=lambda i: sc[i])

    res = {"picker": sc[pick], "random": sc[rand_pick], "best": sc[best]}
    ranks = {}
    for k, v in res.items():
        ranks[k] = len({round(w, 9) for w in res.values() if w < v - 1e-9})
    # distinct better values count
    print("Score = normalised distance to ideal over all goals (lower is better).")
    print(f"Rows in set: {n}")
    print(f"Picker looked at rows {looked}; chose row {pick}, score {sc[pick]:.4f}")
    print(f"Random 12 rows {rand_rows}; best of them row {rand_pick}, score {sc[rand_pick]:.4f}")
    print(f"Best row in whole set: row {best}, score {sc[best]:.4f}")
    print(f"Ranks (0 best): {ranks}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
