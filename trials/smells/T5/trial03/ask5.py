import sys, json
from math import sqrt
from ezr import csv, Tbl, Num


def smelly(tbl, row):
    return 1 if any(row[y.at] == 1 for y in tbl.cols.y) else 0


def best_for_col(tbl, c, rows, flags, base):
    pairs = [(r[c.at], f) for r, f in zip(rows, flags) if r[c.at] != "?"]
    if len(pairs) < 2 * 3:
        return None
    if not isinstance(c, Num):
        out = None
        vals = {}
        for v, f in pairs:
            n, s = vals.get(v, (0, 0))
            vals[v] = (n + 1, s + f)
        for v, (n, s) in vals.items():
            if n < 3:
                continue
            sc = (s / n - base) * sqrt(n)
            if out is None or sc > out[0]:
                out = (sc, {"column": c.name, "value": v}, s / n, n)
        return out
    pairs.sort(key=lambda p: p[0])
    xs = sorted(set(p[0] for p in pairs))
    if len(xs) < 2:
        return None
    step = max(1, len(xs) // 25)
    cands = xs[:-1:step]
    lo_all, hi_all = xs[0], xs[-1]
    out = None
    for t in cands:
        nxt = min(x for x in xs if x > t)
        left = [f for v, f in pairs if v <= t]
        right = [f for v, f in pairs if v > t]
        for side, grp in (("L", left), ("R", right)):
            n = len(grp)
            if n < 3:
                continue
            rate = sum(grp) / n
            sc = (rate - base) * sqrt(n)
            if out is None or sc > out[0]:
                d = ({"column": c.name, "lo": lo_all, "hi": t} if side == "L"
                     else {"column": c.name, "lo": nxt, "hi": hi_all})
                out = (sc, d, rate, n)
    return out


def main(path):
    tbl = Tbl(csv(path))
    rows = tbl.rows
    flags = [smelly(tbl, r) for r in rows]
    base = sum(flags) / max(1, len(flags))
    print("rows: %d, smelly: %d (%.1f%%)" % (len(rows), sum(flags), 100 * base))
    res = []
    for c in tbl.cols.x:
        b = best_for_col(tbl, c, rows, flags, base)
        if b and b[0] > 0:
            res.append(b)
    res.sort(key=lambda t: -t[0])
    res = res[:6]
    print("Metrics most associated with smelly methods (smell rate in range vs base):")
    for sc, d, rate, n in res:
        if "value" in d:
            desc = "%s == %s" % (d["column"], d["value"])
        else:
            desc = "%s in [%s, %s]" % (d["column"], d["lo"], d["hi"])
        print("  %-60s smell rate %.1f%% over %d methods" % (desc, 100 * rate, n))
    print("RESULT " + json.dumps({"factors": [r[1] for r in res]}))


if __name__ == "__main__":
    main(sys.argv[1])
