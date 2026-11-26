import csv
import json
import random
import sys


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def to_f(s):
    try:
        return float(s)
    except Exception:
        return None


def build(header, rows, allowed):
    gi = len(header) - 1
    feats = list(range(gi))
    data = {}
    for i, r in enumerate(rows):
        if allowed is not None and i not in allowed:
            continue
        if len(r) <= gi:
            continue
        g = to_f(r[gi].strip())
        if g is None or g != g:
            continue
        data[i] = (r[:gi], g)
    return feats, data


def make_dist(feats, data):
    ranges = {}
    for c in feats:
        vals = [to_f(v[0][c]) for v in data.values()]
        vals = [v for v in vals if v is not None]
        ranges[c] = (max(vals) - min(vals)) if vals else 0
    def dist(a, b):
        d = 0.0
        for c in feats:
            x, y = a[c].strip(), b[c].strip()
            fx, fy = to_f(x), to_f(y)
            if fx is not None and fy is not None and ranges[c] > 0:
                d += abs(fx - fy) / ranges[c]
            elif x != y:
                d += 1.0
        return d
    return dist


def picker(data, feats, rng, budget=12):
    ids = list(data)
    dist = make_dist(feats, data)
    n0 = min(6, budget, len(ids))
    seen = rng.sample(ids, n0)
    while len(seen) < min(budget, len(ids)):
        rest = [i for i in ids if i not in seen]
        best, bs = None, None
        for i in rest:
            ws = 0.0
            tot = 0.0
            for j in seen:
                w = 1.0 / (dist(data[i][0], data[j][0]) + 1e-6) ** 2
                ws += w
                tot += w * data[j][1]
            s = tot / ws
            if bs is None or s < bs:
                best, bs = i, s
        seen.append(best)
    pick = min(seen, key=lambda i: data[i][1])
    return pick, seen


def main():
    path = sys.argv[1]
    allowed = None
    if len(sys.argv) > 2:
        allowed = set(int(a) for a in sys.argv[2:])
    header, rows = load(path)
    feats, data = build(header, rows, allowed)
    if not data:
        print("No usable rows.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": -1}))
        return
    rng = random.Random(12345)
    pick, seen = picker(data, feats, rng)
    rrng = random.Random(987)
    rand = rrng.sample(list(data), min(12, len(data)))
    rbest = min(rand, key=lambda i: data[i][1])
    best = min(data, key=lambda i: data[i][1])
    pv, rv, bv = data[pick][1], data[rbest][1], data[best][1]
    distinct = sorted({pv, rv, bv})
    rk = lambda v: distinct.index(v)
    print(f"Goal: {header[-1]} (lower is better), {len(data)} candidate rows")
    print(f"My picker (12 evaluated): row {pick}, bill {pv}")
    print(f"Best of 12 random configs: row {rbest}, bill {rv}")
    print(f"Cheapest config in data: row {best}, bill {bv}")
    if pv < rv:
        print("My pick beats the random twelve.")
    elif pv == rv:
        print("My pick ties the random twelve.")
    else:
        print("The random twelve did better this time.")
    if pv == bv:
        print("My pick matches the cheapest config ever seen.")
    else:
        print(f"My pick is {pv - bv:.6g} above the cheapest config.")
    print("RESULT " + json.dumps({"ranks": {"picker": rk(pv), "random": rk(rv), "best": rk(bv)}, "pick": pick}))


if __name__ == "__main__":
    main()
