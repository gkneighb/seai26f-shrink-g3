import sys
from ezr import Tbl, csv, show


def load(path):
    return Tbl(csv(path))


def rank(tbl, idx=None):
    ys = tbl.cols.y
    scored = []
    cand = range(len(tbl.rows)) if idx is None else idx
    for i in cand:
        if i < 0 or i >= len(tbl.rows):
            continue
        r = tbl.rows[i]
        if any(r[y.at] == "?" for y in ys):
            continue
        scored.append((tbl.disty(r), i))
    scored.sort()
    return scored


def main(argv):
    tbl = load(argv[1])
    idx = [int(a) for a in argv[2:]] if len(argv) > 2 else None
    scored = rank(tbl, idx)
    top = scored[:5]
    names = [y.name for y in tbl.cols.y]
    print("Best plans (lowest distance to heaven over %s):" % ", ".join(names))
    for d, i in top:
        r = tbl.rows[i]
        print("row %d  d2h=%s  %s" % (
            i, show(d), " ".join("%s=%s" % (y.name, show(r[y.at])) for y in tbl.cols.y)))
    import json
    print("RESULT " + json.dumps({"best": [i for _, i in top]}))


if __name__ == "__main__":
    main(sys.argv)
