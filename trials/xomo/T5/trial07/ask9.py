import sys
from ezr import csv, Tbl, Num


def vectors(t):
    out = []
    for r in t.rows:
        v = []
        for c in t.cols.x:
            x = r[c.at]
            if x == "?":
                v.append(None)
            elif isinstance(c, Num):
                v.append(c.norm(x))
            else:
                v.append(x)
        out.append(v)
    return out


def d2(a, b):
    s, n = 0.0, 0
    for x, y in zip(a, b):
        if x is None or y is None:
            continue
        n += 1
        if isinstance(x, float):
            s += (x - y) ** 2
        else:
            s += 0 if x == y else 1
    return s / n if n else 1.0


def scores(t, k=5):
    ys = [t.disty(r) if r[t.cols.y[0].at] != "?" else None for r in t.rows]
    good = [y for y in ys if y is not None]
    mu = sum(good) / len(good)
    sd = (sum((y - mu) ** 2 for y in good) / max(1, len(good) - 1)) ** 0.5 + 1e-9
    vs = vectors(t)
    n = len(vs)
    step = max(1, n // 600)
    pool = [j for j in range(0, n, step) if ys[j] is not None]
    out = []
    for i in range(n):
        if ys[i] is None:
            out.append(0.0)
            continue
        near = sorted((d2(vs[i], vs[j]), j) for j in pool if j != i)[:k]
        if not near:
            out.append(0.0)
            continue
        w = [1.0 / (d + 1e-3) for d, _ in near]
        pred = sum(wi * ys[j] for wi, (_, j) in zip(w, near)) / sum(w)
        out.append(abs(ys[i] - pred) / sd)
    return out


def main(argv):
    t = Tbl(csv(argv[0]))
    sc = scores(t)
    order = sorted(range(len(sc)), key=lambda i: -sc[i])
    top = order[:5]
    print("Rows whose goals do not fit what similar plans show (row, misfit score):")
    for i in top:
        print("  row %d  score %.3f" % (i, sc[i]))
    for a in argv[1:]:
        try:
            i = int(a)
            print("  asked row %d  score %.3f" % (i, sc[i]))
        except (ValueError, IndexError):
            pass
    print("RESULT " + __import__("json").dumps({"strange": top}))


if __name__ == "__main__":
    main(sys.argv[1:])
