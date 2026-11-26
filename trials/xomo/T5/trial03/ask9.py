import sys
from ezr import csv, Tbl, Num, Sym, some, srand, the


def vectors(t):
    xs = []
    for r in t.rows:
        xs.append([(c.norm(r[c.at]) if isinstance(c, Num) else r[c.at])
                   for c in t.cols.x])
    return xs


def gap(t, a, b):
    d = 0.0
    for j, c in enumerate(t.cols.x):
        p, q = a[j], b[j]
        if p == "?" and q == "?":
            g = 1
        elif isinstance(c, Num):
            if p == "?":
                p = 0 if q > 0.5 else 1
            if q == "?":
                q = 0 if p > 0.5 else 1
            g = abs(p - q)
        else:
            g = 0 if p == q else 1
        d += g * g
    return d


def scores(t, k=10, cap=400):
    n = len(t.rows)
    xs = vectors(t)
    ys = []
    for r in t.rows:
        ys.append([(y.norm(r[y.at]) if r[y.at] != "?" else None)
                   for y in t.cols.y])
    sds = []
    for j, y in enumerate(t.cols.y):
        sds.append(y.div() and 1 or 1)
    # spread of normalized goals
    spread = []
    for j in range(len(t.cols.y)):
        v = [row[j] for row in ys if row[j] is not None]
        if len(v) < 2:
            spread.append(1.0)
            continue
        m = sum(v) / len(v)
        s = (sum((a - m) ** 2 for a in v) / (len(v) - 1)) ** 0.5
        spread.append(s or 1.0)
    srand(the.seed)
    ref = list(range(n)) if n <= cap else sorted(some(list(range(n)), cap))
    out = []
    for i in range(n):
        ds = sorted((gap(t, xs[i], xs[m]), m) for m in ref if m != i)
        nb = [m for _, m in ds[:k]]
        tot, cnt = 0.0, 0
        for j in range(len(t.cols.y)):
            if ys[i][j] is None:
                continue
            v = [ys[m][j] for m in nb if ys[m][j] is not None]
            if not v:
                continue
            res = (ys[i][j] - sum(v) / len(v)) / spread[j]
            tot += res * res
            cnt += 1
        out.append((tot / cnt) ** 0.5 if cnt else 0.0)
    return out


def main(argv):
    t = Tbl(csv(argv[1]))
    sc = scores(t)
    order = sorted(range(len(sc)), key=lambda i: (-sc[i], i))
    top = order[:5]
    print("Rows whose goals (effort, months, defects, risks) least match "
          "what similar plans (by their inputs) show; higher = stranger:")
    for i in top:
        print("  row %d  strangeness %.3f" % (i, sc[i]))
    for a in argv[2:]:
        try:
            i = int(a)
            print("  asked row %d  strangeness %.3f  rank %d"
                  % (i, sc[i], order.index(i) + 1))
        except (ValueError, IndexError):
            pass
    import json
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main(sys.argv)
