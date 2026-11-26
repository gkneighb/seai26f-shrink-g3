import sys
import json
from ezr import Tbl, csv, Cols, minkowski, show


def d2h(cols, row):
    return minkowski(cols.y, lambda y: abs(y.norm(row[y.at]) - y.heaven))


def dx(cols, a, b):
    return minkowski(cols.x, lambda c: c.dist(a[c.at], b[c.at]))


def stream(rows, names, warm=10, k=5, q=0.25):
    cols = Cols(names)
    hist = []
    flagged = []
    for i, row in enumerate(rows):
        if len(hist) >= warm:
            ys = sorted(d2h(cols, r) for r in hist)
            thr = ys[max(0, int(len(ys) * q) - 1)]
            near = sorted(((dx(cols, row, r), r) for r in hist),
                          key=lambda p: p[0])[:k]
            num = den = 0.0
            for d, r in near:
                w = 1.0 / (d + 1e-3)
                num += w * d2h(cols, r)
                den += w
            pred = num / den
            if pred <= thr:
                flagged.append(i)
        # goals are now revealed; learn from this row
        cols.add(row)
        if all(row[y.at] != "?" for y in cols.y):
            hist.append(row)
    return flagged


def main(argv):
    rows = list(csv(argv[1]))
    names = rows[0]
    data = rows[1:]
    flagged = stream(data, names)
    print("Flagged %d of %d arriving plans as likely top-quarter:"
          % (len(flagged), len(data)))
    print(" ".join(str(i) for i in flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv)
