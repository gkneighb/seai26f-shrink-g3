import sys, json
from math import sqrt
from ezr import Tbl, csv, adds


def candidates(rows, c, at, ys_all):
    """Groups of rows for one column: single values, or quantile ranges."""
    vals = [(r[c.at], r[at]) for r in rows if r[c.at] != "?" and r[at] != "?"]
    distinct = sorted(set(v for v, _ in vals), key=lambda v: (str(type(v)), v))
    out = []
    if len(distinct) <= 12:
        for d in distinct:
            out.append(({"column": c.name, "value": d},
                        [y for v, y in vals if v == d]))
    else:
        vs = sorted(vals, key=lambda p: p[0])
        n = len(vs)
        for q in range(4):
            part = vs[q * n // 4:(q + 1) * n // 4]
            if part:
                out.append(({"column": c.name, "lo": part[0][0],
                             "hi": part[-1][0]}, [y for _, y in part]))
    return out


def main(path, picks=None):
    t = Tbl(csv(path))
    y = t.cols.y[0]
    at = y.at
    rows = [r for r in t.rows if r[at] != "?"]
    allys = adds([r[at] for r in rows])
    N, mu, sd = allys.n, allys.mid(), allys.div() + 1e-32
    print("Rows: %d, mean bill %.4g, sd %.4g" % (N, mu, sd))
    best = []
    for c in t.cols.x:
        top = None
        for f, ys in candidates(rows, c, at, None):
            n = len(ys)
            if n < 3 or n >= N:
                continue
            m = sum(ys) / n
            score = (m - mu) / sd * sqrt(n * (N - n) / N)
            if top is None or score > top[0]:
                top = (score, f, n, m)
        if top and top[0] > 0:
            best.append(top)
    best.sort(key=lambda z: -z[0])
    best = best[:6]
    print("Factors most associated with expensive runs:")
    for s, f, n, m in best:
        if "value" in f:
            d = "%s = %s" % (f["column"], f["value"])
        else:
            d = "%s in %s..%s" % (f["column"], f["lo"], f["hi"])
        print("  %s: n=%d, mean bill %.4g (overall %.4g), score %.2f"
              % (d, n, m, mu, s))
    print("RESULT " + json.dumps({"factors": [f for _, f, _, _ in best]}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
