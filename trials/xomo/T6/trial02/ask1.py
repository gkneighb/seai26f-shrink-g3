import sys, json
from ezr import Tbl, csv


def load(path):
    t = Tbl(csv(path))
    return t


def rank(t, idxs=None):
    ys = t.cols.y
    cand = range(len(t.rows)) if idxs is None else idxs
    scored = []
    for i in cand:
        if i < 0 or i >= len(t.rows):
            continue
        r = t.rows[i]
        if any(r[y.at] == "?" for y in ys):
            continue
        scored.append((t.disty(r), i))
    scored.sort()
    return scored


def main(argv):
    t = load(argv[1])
    idxs = [int(a) for a in argv[2:]] if len(argv) > 2 else None
    scored = rank(t, idxs)
    top = scored[:5]
    names = [y.name for y in t.cols.y]
    print("Best plans (lowest distance to heaven across %s):" % ", ".join(names))
    for d, i in top:
        r = t.rows[i]
        goals = ", ".join("%s=%s" % (y.name, r[y.at]) for y in t.cols.y)
        print("row %d  d2h=%.4f  %s" % (i, d, goals))
    print("RESULT " + json.dumps({"best": [i for _, i in top]}))


if __name__ == "__main__":
    main(sys.argv)
