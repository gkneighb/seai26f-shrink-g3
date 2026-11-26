import sys, json
from ezr import Tbl, csv


def encode(t, rows):
    # Per-row vector of normalised x values (Num) or raw symbols (Sym).
    cols = t.cols.x
    out = []
    for r in rows:
        v = []
        for c in cols:
            x = r[c.at]
            if x == "?":
                v.append(None)
            elif hasattr(c, "mu"):
                try:
                    v.append(c.norm(float(x)))
                except Exception:
                    v.append(None)
            else:
                v.append(x)
        out.append(v)
    return out, [hasattr(c, "mu") for c in cols]


def dist(a, b, isnum):
    d = 0.0
    for x, y, n in zip(a, b, isnum):
        if x is None or y is None:
            g = 0.5
        elif n:
            g = abs(x - y)
        else:
            g = 0 if x == y else 1
        d += g * g
    return (d / max(1, len(a))) ** 0.5


def strangest(t, ids, k=5, nref=80, knn=5):
    vecs, isnum = encode(t, [t.rows[i] for i in ids])
    n = len(ids)
    step = max(1, n // nref)
    ref = list(range(0, n, step))[:nref]
    scores = []
    for a in range(n):
        ds = sorted(dist(vecs[a], vecs[b], isnum) for b in ref if b != a)
        near = ds[:knn]
        scores.append(sum(near) / len(near) if near else 0)
    order = sorted(range(n), key=lambda a: (-scores[a], ids[a]))
    return [(ids[a], scores[a]) for a in order[:k]]


def main(path, only=None):
    t = Tbl(csv(path))
    ids = list(range(len(t.rows)))
    if only:
        ids = [i for i in only if 0 <= i < len(t.rows)]
    top = strangest(t, ids)
    print("Methods least like the rest of the codebase (outlier score = mean distance")
    print("to nearest neighbours over the metric columns; high may suggest generated code):")
    names = t.cols.names
    show = [n for n in ("LOC_method", "CYCLO_method", "NOLV_method", "ATFD_method") if n in names]
    for i, s in top:
        r = t.rows[i]
        print("row %d score %.3f %s" % (i, s, {n: r[names.index(n)] for n in show}))
    print("RESULT " + json.dumps({"strange": [i for i, _ in top]}))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0], [int(a) for a in args[1:]] or None)
