import sys, json
from ezr import Tbl, csv
from ask4 import isnum


def dist(a, b, xs, spans):
    d = 0.0
    for c, sp in zip(xs, spans):
        x, y = a[c], b[c]
        if isnum(x) and isnum(y):
            d += ((x - y) / sp) ** 2
        else:
            d += 0 if x == y else 1
    return d ** 0.5


def main(path, picks=None):
    t = Tbl(csv(path))
    gi = t.cols.y[0].at
    xs = [c.at for c in t.cols.x]
    rows = t.rows
    spans = []
    for c in xs:
        vals = [r[c] for r in rows if isnum(r[c])]
        spans.append((max(vals) - min(vals)) or 1 if vals else 1)
    idx = [i for i, r in enumerate(rows) if isnum(r[gi])]
    ys = sorted(rows[i][gi] for i in idx)
    scale = (ys[-1] - ys[0]) or 1
    k = 5
    res = []
    for i in idx:
        sc = []
        for j in idx:
            if j != i:
                sc.append((dist(rows[i], rows[j], xs, spans), rows[j][gi]))
        sc.sort(key=lambda p: p[0])
        near = sc[:k]
        w = [1.0 / (d + 1e-3) for d, _ in near]
        p = sum(wi * y for wi, (_, y) in zip(w, near)) / sum(w)
        res.append((abs(rows[i][gi] - p) / scale, i, rows[i][gi], p))
    res.sort(key=lambda r: -r[0])
    top = res[:5]
    print("Runs whose bill least fits their settings (actual vs neighbour-predicted):")
    for s, i, y, p in top:
        print("  row %d: bill %.4g, expected about %.4g" % (i, y, p))
    print("RESULT " + json.dumps({"strange": [i for _, i, _, _ in top]}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
