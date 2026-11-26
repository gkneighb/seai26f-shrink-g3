import sys, json
from ezr import csv, Tbl, Num, some


def vectors(t):
    cols = t.cols.x
    vecs = []
    for r in t.rows:
        v = []
        for c in cols:
            x = r[c.at]
            if x == "?":
                v.append(None)
            elif isinstance(c, Num):
                try:
                    v.append(c.norm(float(x)))
                except Exception:
                    v.append(None)
            else:
                v.append(x)
        vecs.append(v)
    return cols, vecs


def gap(cols, a, b):
    d = 0.0
    for c, x, y in zip(cols, a, b):
        if x is None or y is None:
            d += 0.25
        elif isinstance(c, Num):
            e = x - y
            d += e * e
        else:
            d += 0 if x == y else 1
    return (d / (len(cols) or 1)) ** 0.5


def main(path):
    t = Tbl(csv(path))
    n = len(t.rows)
    if n == 0:
        print("no rows")
        print("RESULT " + json.dumps({"strange": []}))
        return
    cols, vecs = vectors(t)
    ref = some(list(range(n)), 60)
    k = 5
    scores = []
    for i in range(n):
        ds = sorted(gap(cols, vecs[i], vecs[j]) for j in ref if j != i)[:k]
        scores.append(sum(ds) / len(ds) if ds else 0.0)
    order = sorted(range(n), key=lambda i: (-scores[i], i))
    top = order[:5]
    names = t.cols.names
    print("Methods least like the rest of the codebase "
          "(mean distance to nearest neighbours in x-space):")
    for i in top:
        r = t.rows[i]
        big = sorted(
            ((abs(vecs[i][m] - 0.5) if isinstance(c, Num) and vecs[i][m] is not None else 0, c.name, r[c.at])
             for m, c in enumerate(cols)), reverse=True)[:3]
        print("row %d score %.3f; most unusual: %s" % (
            i, scores[i], ", ".join("%s=%s" % (nm, v) for _, nm, v in big)))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main(sys.argv[1])
