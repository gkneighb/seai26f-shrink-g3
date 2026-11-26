import sys, json
from ezr import Tbl, csv


def load(file):
    t = Tbl(csv(file))
    return t


def cheapest(t, allowed=None, k=5):
    y = t.cols.y[0]
    cands = []
    for i, r in enumerate(t.rows):
        if allowed is not None and i not in allowed:
            continue
        v = r[y.at]
        if v == "?" or not isinstance(v, (int, float)):
            continue
        cands.append((v, i))
    cands.sort()
    return cands[:k], cands


def main(argv):
    t = load(argv[0])
    allowed = None
    if len(argv) > 1:
        allowed = {int(a) for a in argv[1:]}
    top, cands = cheapest(t, allowed)
    y = t.cols.y[0]
    vals = sorted(v for v, _ in cands)
    if vals:
        med = vals[len(vals) // 2]
        print("rows considered: %d, median %s: %.4g, min: %.4g, max: %.4g"
              % (len(vals), y.name, med, vals[0], vals[-1]))
    print("Cheapest past training configs (lowest %s):" % y.name)
    names = t.cols.names
    for v, i in top:
        r = t.rows[i]
        desc = ", ".join("%s=%s" % (c.name, r[c.at]) for c in t.cols.x)
        print("row %d: bill=%.4g | %s" % (i, v, desc))
    print("RESULT " + json.dumps({"best": [i for _, i in top]}))


if __name__ == "__main__":
    main(sys.argv[1:])
