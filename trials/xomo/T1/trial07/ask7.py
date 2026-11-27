import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r and any(c.strip() for c in r)]
    return header, rows


def roles(header):
    ind, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            goals.append((i, h[-1]))
        else:
            ind.append(i)
    return ind, goals


def num(v):
    try:
        return float(v)
    except Exception:
        return None


def build_vectors(header, rows, ind):
    cols = []
    for i in ind:
        vals = [r[i].strip() if i < len(r) else "?" for r in rows]
        isnum = header[i][0].isupper()
        if isnum:
            nums = [num(v) for v in vals if v != "?"]
            nums = [x for x in nums if x is not None]
            if not nums:
                continue
            lo, hi = min(nums), max(nums)
            span = (hi - lo) or 1.0
            cols.append(("n", [None if (v == "?" or num(v) is None) else (num(v) - lo) / span for v in vals]))
        else:
            cols.append(("s", [None if v == "?" else v for v in vals]))
    return cols


def dist(cols, a, b):
    t = 0.0
    for kind, vals in cols:
        x, y = vals[a], vals[b]
        if x is None or y is None:
            t += 0.25
        elif kind == "n":
            t += (x - y) ** 2
        else:
            t += 0.0 if x == y else 1.0
    return t ** 0.5


def main():
    path = sys.argv[1]
    header, rows = load(path)
    ind, goals = roles(header)
    n = len(rows)
    cols = build_vectors(header, rows, ind)
    budget = min(12, n)

    D = {}

    def d(a, b):
        k = (a, b) if a < b else (b, a)
        if k not in D:
            D[k] = dist(cols, a, b)
        return D[k]

    raw = {}

    def look(i):
        vals = []
        for gi, _ in goals:
            v = num(rows[i][gi]) if gi < len(rows[i]) else None
            vals.append(v)
        raw[i] = vals

    def scores():
        # normalised, lower is better, using labelled range
        res = {}
        rng = []
        for k, (gi, sign) in enumerate(goals):
            vs = [raw[i][k] for i in raw if raw[i][k] is not None]
            if vs:
                rng.append((min(vs), max(vs) - min(vs) or 1.0))
            else:
                rng.append((0, 1.0))
        for i, vals in raw.items():
            t, c = 0.0, 0
            for k, v in enumerate(vals):
                if v is None:
                    continue
                z = (v - rng[k][0]) / rng[k][1]
                if goals[k][1] == "+":
                    z = 1 - z
                t += z * z
                c += 1
            res[i] = (t / max(c, 1)) ** 0.5
        return res

    def predict(i, sc):
        ws, tot = 0.0, 0.0
        for j, s in sc.items():
            w = 1.0 / (d(i, j) ** 2 + 1e-6)
            ws += w
            tot += w * s
        return tot / ws

    if n == 0:
        print("No data")
        print("RESULT " + json.dumps({"labelled": [], "picks": []}))
        return

    # initial: farthest point sampling starting from the most central row
    cen = min(range(n), key=lambda i: sum(d(i, j) for j in range(0, n, max(1, n // 50))))
    chosen = [cen]
    init = min(5, budget)
    while len(chosen) < init:
        best = max((i for i in range(n) if i not in chosen),
                   key=lambda i: min(d(i, j) for j in chosen))
        chosen.append(best)
    for i in chosen:
        look(i)

    while len(raw) < budget:
        sc = scores()
        cand = [i for i in range(n) if i not in raw]
        if not cand:
            break
        def acq(i):
            md = min(d(i, j) for j in raw)
            return predict(i, sc) - 0.15 * md
        nxt = min(cand, key=acq)
        look(nxt)

    sc = scores()
    est = {}
    for i in range(n):
        est[i] = sc[i] if i in sc else predict(i, sc)
    order = sorted(range(n), key=lambda i: est[i])
    picks = order[:budget]

    print("Looked at the goals of %d plans; recommended %d plans for full cost review." % (len(raw), len(picks)))
    print("Plans (row numbers, best first): %s" % picks)
    best = min(sc, key=lambda i: sc[i])
    print("Best verified plan so far: row %d" % best)
    print("RESULT " + json.dumps({"labelled": sorted(raw), "picks": picks}))


if __name__ == "__main__":
    main()
