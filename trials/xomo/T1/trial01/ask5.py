import csv
import json
import sys


def load(path, subset=None):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    if subset:
        rows = [rows[i] for i in subset if 0 <= i < len(rows)]
    return header, rows


def parse(header, rows):
    cols = []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        goal = h[-1] in "+-"
        num = h[0].isupper()
        cols.append((i, h, num, goal))
    data = []
    for r in rows:
        d = {}
        for i, h, num, goal in cols:
            v = r[i].strip() if i < len(r) else "?"
            if v == "?" or v == "":
                d[h] = None
            elif num:
                try:
                    d[h] = float(v)
                except ValueError:
                    d[h] = None
            else:
                d[h] = v
        data.append(d)
    return cols, data


def badness(cols, data):
    goals = [(h, h[-1]) for i, h, n, g in cols if g and n]
    stats = {}
    for h, s in goals:
        vs = [d[h] for d in data if d[h] is not None]
        if vs:
            stats[h] = (min(vs), max(vs), s)
    scores = []
    for d in data:
        tot, k = 0.0, 0
        for h, (lo, hi, s) in stats.items():
            v = d[h]
            if v is None or hi == lo:
                continue
            x = (v - lo) / (hi - lo)
            if s == "+":
                x = 1 - x
            tot += x * x
            k += 1
        scores.append((tot / k) ** 0.5 if k else 0.0)
    return scores


def score(inb, inr, nb, nr):
    if nb == 0 or nr == 0:
        return 0.0
    b = inb / nb
    r = inr / nr
    if b <= r:
        return 0.0
    return b * b / (b + r + 1e-9)


def candidates(vals):
    ds = sorted(set(vals))
    if len(ds) > 14:
        pts = [ds[int(j * (len(ds) - 1) / 13)] for j in range(14)]
        ds = sorted(set(pts))
    return ds


def best_for_column(h, num, data, bad):
    nb = sum(bad)
    nr = len(bad) - nb
    best = (0.0, None)
    idx = [k for k, d in enumerate(data) if d[h] is not None]
    if not idx:
        return best
    if not num:
        for v in set(data[k][h] for k in idx):
            inb = sum(1 for k in idx if data[k][h] == v and bad[k])
            inr = sum(1 for k in idx if data[k][h] == v and not bad[k])
            s = score(inb, inr, nb, nr)
            if s > best[0]:
                best = (s, {"column": h, "value": v})
        return best
    ds = candidates([data[k][h] for k in idx])
    for a in range(len(ds)):
        for z in range(a, len(ds)):
            lo, hi = ds[a], ds[z]
            if a == 0 and z == len(ds) - 1:
                continue
            inb = sum(1 for k in idx if bad[k] and lo <= data[k][h] <= hi)
            inr = sum(1 for k in idx if not bad[k] and lo <= data[k][h] <= hi)
            s = score(inb, inr, nb, nr)
            # slight preference for simpler (narrower-spec) ranges on ties
            if s > best[0] + 1e-9:
                best = (s, {"column": h, "lo": lo, "hi": hi})
    return best


def fmt(x):
    return int(x) if isinstance(x, float) and x == int(x) else x


def main():
    if len(sys.argv) < 2:
        print("usage: script.py data.csv [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        try:
            subset = [int(a) for a in sys.argv[2:]]
        except ValueError:
            subset = None
    header, rows = load(sys.argv[1], subset)
    cols, data = parse(header, rows)
    if not data:
        print("No data")
        print("RESULT " + json.dumps({"factors": []}))
        return
    sc = badness(cols, data)
    order = sorted(sc)
    cut = order[int(len(order) * 0.75)] if len(order) > 1 else order[0]
    bad = [s > cut or (s == cut and s > order[0]) for s in sc]
    if sum(bad) == 0:
        bad = [s >= cut for s in sc]
    nbad = sum(bad)
    print("Rows: %d, 'bad' (worst quartile on combined effort/months/defects/risk): %d" % (len(data), nbad))
    res = []
    for i, h, num, goal in cols:
        if goal:
            continue
        s, f = best_for_column(h, num, data, bad)
        if f and s > 0:
            res.append((s, f))
    res.sort(key=lambda t: -t[0])
    res = res[:6]
    print("Factors most common among bad plans (most important first):")
    factors = []
    for s, f in res:
        if "value" in f:
            print("  %s = %s (score %.3f)" % (f["column"], f["value"], s))
        else:
            f = {"column": f["column"], "lo": fmt(f["lo"]), "hi": fmt(f["hi"])}
            print("  %s in %s..%s (score %.3f)" % (f["column"], f["lo"], f["hi"], s))
        factors.append(f)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
