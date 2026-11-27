import sys, json
from math import sqrt
from ezr import csv, Tbl
from ask1 import load


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def stat(vals):
    n = len(vals)
    if n == 0:
        return 0, 0.0, 0.0
    mu = sum(vals) / n
    var = sum((v - mu) ** 2 for v in vals) / max(1, n - 1)
    return n, mu, var


def score(inn, out, sd):
    n1, m1, _ = stat(inn)
    n2, m2, _ = stat(out)
    if n1 == 0 or n2 == 0:
        return -1e9
    return (m1 - m2) / (sd + 1e-32) * sqrt(n1 * n2 / (n1 + n2))


def candidates(vals, maxk=12):
    d = sorted(set(vals))
    if len(d) <= maxk:
        return d
    s = sorted(vals)
    out = set()
    for q in range(maxk + 1):
        out.add(s[min(len(s) - 1, q * (len(s) - 1) // maxk)])
    return sorted(out)


def best_for_column(pairs, sd, minn):
    xs = [p[0] for p in pairs]
    best = None
    if all(isnum(x) for x in xs):
        cs = candidates(xs)
        for i in range(len(cs)):
            for j in range(i, len(cs)):
                lo, hi = cs[i], cs[j]
                if lo == cs[0] and hi == cs[-1]:
                    continue
                inn = [y for x, y in pairs if lo <= x <= hi]
                out = [y for x, y in pairs if not (lo <= x <= hi)]
                if len(inn) < minn or len(out) < minn:
                    continue
                s = score(inn, out, sd)
                if best is None or s > best[0]:
                    best = (s, lo, hi, len(inn))
    else:
        for v in sorted(set(xs), key=str):
            inn = [y for x, y in pairs if x == v]
            out = [y for x, y in pairs if x != v]
            if len(inn) < minn or len(out) < minn:
                continue
            s = score(inn, out, sd)
            if best is None or s > best[0]:
                best = (s, v, v, len(inn))
    return best


def explain(tbl, only=None):
    y = tbl.cols.y[0]
    idx = range(len(tbl.rows)) if only is None else \
        [i for i in only if 0 <= i < len(tbl.rows)]
    rows = [tbl.rows[i] for i in idx if tbl.rows[i][y.at] != "?"]
    ys = [r[y.at] for r in rows]
    n, mu, var = stat(ys)
    sd = sqrt(var)
    minn = max(3, int(0.05 * n))
    found = []
    for c in tbl.cols.x:
        pairs = [(r[c.at], r[y.at]) for r in rows if r[c.at] != "?"]
        if len(pairs) < 2 * minn:
            continue
        b = best_for_column(pairs, sd, minn)
        if b and b[0] > 0:
            inn = [yy for x, yy in pairs if b[1] <= x <= b[2]] \
                if all(isnum(x) for x, _ in pairs) else \
                [yy for x, yy in pairs if x == b[1]]
            found.append((b[0], c.name, b[1], b[2], b[3], sum(inn) / len(inn)))
    found.sort(key=lambda t: -t[0])
    return y, mu, found[:6]


def main(argv):
    tbl = load(argv[1])
    only = [int(a) for a in argv[2:]] if len(argv) > 2 else None
    y, mu, top = explain(tbl, only)
    print("Knobs most associated with expensive runs (higher %s); overall mean bill %.4g"
          % (y.name, mu))
    factors = []
    for s, name, lo, hi, n, m in top:
        if lo == hi:
            desc = "%s = %s" % (name, lo)
            factors.append({"column": name, "value": lo})
        else:
            desc = "%s in [%s, %s]" % (name, lo, hi)
            factors.append({"column": name, "lo": lo, "hi": hi})
        print("%s: %d runs, mean bill %.4g (score %.2f)" % (desc, n, m, s))
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main(sys.argv)
