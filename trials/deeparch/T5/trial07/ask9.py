import sys, json
from ezr import csv, Tbl, Num


def load(path):
    t = Tbl(csv(path))
    return t


def scores(t, k=7):
    xs = t.cols.x
    y = t.cols.y[0]
    rows = t.rows
    lo, hi = {}, {}
    for c in xs:
        if isinstance(c, Num):
            v = [r[c.at] for r in rows if r[c.at] != "?"]
            lo[c.at], hi[c.at] = min(v), max(v)

    def d(a, b):
        s = 0.0
        for c in xs:
            p, q = a[c.at], b[c.at]
            if isinstance(c, Num):
                if p == "?" or q == "?":
                    g = 1
                else:
                    r = hi[c.at] - lo[c.at]
                    g = abs(p - q) / r if r else 0
            else:
                g = 0 if p == q else 1
            s += g * g
        return s ** 0.5

    ok = [i for i, r in enumerate(rows) if r[y.at] != "?"]
    ys = [rows[i][y.at] for i in ok]
    n = len(ys)
    mu = sum(ys) / max(n, 1)
    gsd = (sum((v - mu) ** 2 for v in ys) / max(n - 1, 1)) ** 0.5 or 1.0
    out = {}
    for i in ok:
        ds = sorted((d(rows[i], rows[j]), j) for j in ok if j != i)[:k]
        if not ds:
            out[i] = 0
            continue
        w = [1 / (dd + 1e-3) for dd, _ in ds]
        vals = [rows[j][y.at] for _, j in ds]
        pred = sum(a * b for a, b in zip(w, vals)) / sum(w)
        m = sum(vals) / len(vals)
        lsd = (sum((v - m) ** 2 for v in vals) / max(len(vals) - 1, 1)) ** 0.5
        out[i] = abs(rows[i][y.at] - pred) / (0.5 * lsd + 0.5 * gsd * 0.3 + 1e-9)
    return out


def main():
    t = load(sys.argv[1])
    sc = scores(t)
    order = sorted(sc, key=lambda i: -sc[i])
    top = order[:5]
    print("Rows whose bill fits their settings worst (neighbour-based residual):")
    for i in top:
        print(" row %d  bill=%s  score=%.3f" % (i, t.rows[i][t.cols.y[0].at], sc[i]))
    for a in sys.argv[2:]:
        try:
            i = int(a)
            print(" asked row %d score=%.3f" % (i, sc.get(i, 0)))
        except ValueError:
            pass
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
