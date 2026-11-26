import csv
import json
import math
import random
import sys

EPS = 0.02


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r and any(c.strip() for c in r)]
    return header, rows


def analyse(header, rows):
    goals, xs = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("-") or h.endswith("+"):
            goals.append((i, 1 if h.endswith("+") else -1))
        else:
            xs.append((i, h[0].isupper()))
    return goals, xs


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def build(header, rows):
    goals, xs = analyse(header, rows)
    data = []
    for n, r in enumerate(rows):
        r = [c.strip() for c in r] + [""] * (len(header) - len(r))
        g = [num(r[i]) for i, _ in goals]
        if any(v is None or r[i] == "?" for v, (i, _) in zip(g, goals)):
            g = None
        data.append((n, r, g))
    valid = [d for d in data if d[2] is not None]
    lo = [min(d[2][k] for d in valid) for k in range(len(goals))]
    hi = [max(d[2][k] for d in valid) for k in range(len(goals))]
    scores = {}
    for n, r, g in valid:
        s = 0.0
        for k, (i, sign) in enumerate(goals):
            span = hi[k] - lo[k] or 1.0
            z = (g[k] - lo[k]) / span
            if sign > 0:
                z = 1 - z
            s += z * z
        scores[n] = math.sqrt(s / max(1, len(goals)))
    # x-space distance
    xr = {}
    for k, (i, isnum) in enumerate(xs):
        if isnum:
            vals = [num(r[i]) for _, r, _ in data if num(r[i]) is not None]
            if vals:
                xr[i] = (min(vals), (max(vals) - min(vals)) or 1.0)
    def dist(a, b):
        d = 0.0
        for i, isnum in xs:
            x, y = a[i], b[i]
            if x == "?" or y == "?":
                d += 1
            elif i in xr and num(x) is not None and num(y) is not None:
                d += ((num(x) - num(y)) / xr[i][1]) ** 2
            elif x != y:
                d += 1
        return d
    return data, scores, dist, goals


def picker(pool, scores, data, dist):
    rng = random.Random(1)
    pool = list(pool)
    first = rng.sample(pool, min(8, len(pool)))
    seen = set(first)
    best = min(first, key=lambda n: scores[n])
    rest = [n for n in pool if n not in seen]
    rest.sort(key=lambda n: dist(data[best][1], data[n][1]))
    for n in rest[: max(0, 12 - len(first))]:
        seen.add(n)
    return min(seen, key=lambda n: scores[n]), len(seen)


def main():
    path = sys.argv[1]
    header, rows = load(path)
    data, scores, dist, goals = build(header, rows)
    if not scores:
        print("No usable rows.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": -1}))
        return
    pool = [n for n in scores]
    if len(sys.argv) > 2:
        try:
            req = [int(a) for a in sys.argv[2:]]
            req = [n for n in req if n in scores]
            if req:
                pool = req
        except ValueError:
            pass
    pick, looked = picker(pool, scores, data, dist)
    rng = random.Random(2)
    rsample = rng.sample(pool, min(12, len(pool)))
    rpick = min(rsample, key=lambda n: scores[n])
    best = min(scores, key=lambda n: scores[n])
    sc = {"picker": scores[pick], "random": scores[rpick], "best": scores[best]}
    order = sorted(sc, key=lambda k: sc[k])
    ranks = {}
    rank = 0
    ref = None
    for k in order:
        if ref is None:
            ref = sc[k]
        elif sc[k] - ref > EPS:
            rank += 1
            ref = sc[k]
        ranks[k] = rank
    print("Distance to ideal (0 = best on all goals, normalised, lower is better)")
    print("Rows examined by picker: %d of %d" % (looked, len(rows)))
    names = {"picker": pick, "random": rpick, "best": best}
    for k in ("picker", "random", "best"):
        n = names[k]
        gv = {header[i]: data[n][2][j] for j, (i, _) in enumerate(goals)}
        print("%-7s row %-5d score %.4f rank %d goals %s" % (k, n, sc[k], ranks[k], gv))
    print("Scores within %.2f are treated as indistinguishable (same rank)." % EPS)
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
