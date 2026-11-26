import sys, json
from ezr import Tbl, csv, Num


def load(path):
    t = Tbl(csv(path))
    return t


def scores(t):
    import numpy as np
    xs, ys = t.cols.x, t.cols.y
    rows = t.rows
    n = len(rows)
    y = np.array([float(r[ys[0].at]) if r[ys[0].at] != "?" else np.nan
                  for r in rows])
    cols = []
    for c in xs:
        if isinstance(c, Num):
            v = np.array([float(r[c.at]) if r[c.at] != "?" else np.nan
                          for r in rows])
            lo, hi = np.nanmin(v), np.nanmax(v)
            v = (v - lo) / (hi - lo + 1e-32)
            v = np.where(np.isnan(v), 0.5, v)
        else:
            vals = {}
            v = np.array([vals.setdefault(r[c.at], len(vals)) for r in rows], float)
            cols.append(("s", v))
            continue
        cols.append(("n", v))
    k = 5
    res = np.zeros(n)
    ok = ~np.isnan(y)
    for i in range(n):
        d = np.zeros(n)
        for kind, v in cols:
            if kind == "n":
                d += (v - v[i]) ** 2
            else:
                d += (v != v[i]).astype(float)
        d[i] = np.inf
        d[~ok] = np.inf
        idx = np.argpartition(d, k)[:k]
        res[i] = y[i] - np.median(y[idx]) if ok[i] else 0
    a = np.abs(res)
    mad = np.median(a[ok]) + 1e-12
    sc = a / mad
    sc[~ok] = -1
    return sc


def main():
    path = sys.argv[1]
    t = load(path)
    sc = scores(t)
    cand = list(range(len(t.rows)))
    if len(sys.argv) > 2:
        try:
            sub = [int(a) for a in sys.argv[2:]]
            cand = [r for r in sub if 0 <= r < len(t.rows)]
        except ValueError:
            pass
    order = sorted(cand, key=lambda r: -sc[r])[:5]
    print("Rows whose bill fits their settings worst (residual vs similar runs):")
    for r in order:
        print("row %d  bill=%s  score=%.2f" % (r, t.rows[r][t.cols.y[0].at], sc[r]))
    print("RESULT " + json.dumps({"strange": order}))


if __name__ == "__main__":
    main()
