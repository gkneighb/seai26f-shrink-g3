import sys, json
from math import sqrt
from ezr import Tbl, csv, Num


def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def candidates(vals):
    """vals: list of (x, y). Yield (desc, member-test)."""
    xs = sorted(set(x for x, _ in vals))
    if len(xs) <= 6:
        for v in xs:
            yield {"value": v}, (lambda x, v=v: x == v)
        return
    if not all(num(x) for x in xs):
        for v in xs:
            yield {"value": v}, (lambda x, v=v: x == v)
        return
    srt = sorted(x for x, _ in vals)
    n = len(srt)
    for parts in (2, 4):
        for k in range(parts):
            lo = srt[k * n // parts]
            hi = srt[(k + 1) * n // parts - 1]
            yield {"lo": lo, "hi": hi}, (lambda x, lo=lo, hi=hi: lo <= x <= hi)


def main(path, picks=None):
    tbl = Tbl(csv(path))
    goal = tbl.cols.y[0]
    rows = [r for r in tbl.rows if num(r[goal.at])]
    ys = [r[goal.at] for r in rows]
    n = len(ys)
    if n < 4:
        print("Not enough data")
        print("RESULT " + json.dumps({"factors": []}))
        return
    mu = sum(ys) / n
    sd = sqrt(sum((y - mu) ** 2 for y in ys) / (n - 1)) or 1.0
    thr = sorted(ys)[int(n * 0.75)]
    base = sum(1 for y in ys if y >= thr) / n
    best = []
    for c in tbl.cols.x:
        vals = [(r[c.at], r[goal.at]) for r in rows if r[c.at] != "?"]
        if len(vals) < 4:
            continue
        top = None
        for desc, test in candidates(vals):
            g = [y for x, y in vals if test(x)]
            m = len(g)
            if m < max(3, 0.05 * n) or m == len(vals):
                continue
            gm = sum(g) / m
            score = (gm - mu) / sd * sqrt(m)
            if score <= 0:
                continue
            frac = sum(1 for y in g if y >= thr) / m
            if top is None or score > top[0]:
                top = (score, desc, gm, frac, m)
        if top:
            d = dict(top[1])
            d["column"] = c.name
            best.append((top[0], d, top[2], top[3], top[4]))
    best.sort(key=lambda t: -t[0])
    best = best[:6]
    print("Expensive runs (bill >= %.4g, top quarter; overall mean %.4g):" % (thr, mu))
    factors = []
    for s, d, gm, frac, m in best:
        if "value" in d:
            what = "%s = %s" % (d["column"], d["value"])
            f = {"column": d["column"], "value": d["value"]}
        else:
            what = "%s in [%s, %s]" % (d["column"], d["lo"], d["hi"])
            f = {"column": d["column"], "lo": d["lo"], "hi": d["hi"]}
        print("  %s: %d rows, mean bill %.4g, %.0f%% are expensive (base %.0f%%)"
              % (what, m, gm, 100 * frac, 100 * base))
        factors.append(f)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
