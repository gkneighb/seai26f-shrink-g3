import sys
from ezr import Tbl, Tree, csv, the, TINY
import json


def analyse(path):
    tbl = Tbl(csv(path))
    rows = tbl.rows
    g = tbl.cols.y[0].at
    the.maxd = 6
    the.leaf = 5
    idx = [i for i, r in enumerate(rows) if r[g] != "?"]
    good = [rows[i] for i in idx]
    Y = lambda r: r[g]
    tree = Tree(tbl, good, Y)
    gsd = tbl.cols.y[0].div() + TINY
    scores = []
    for i in idx:
        r = rows[i]
        t = tree
        while t.at is not None:
            c = tbl.cols.all[t.at]
            t = t.yes if c.holds(r[t.at], t.v) else t.no
        col = t.here.cols.all[g]
        sd = col.div()
        s = abs(r[g] - col.mid()) / (sd + 0.1 * gsd + TINY)
        scores.append((s, i))
    scores.sort(key=lambda p: (-p[0], p[1]))
    return scores


def main():
    path = sys.argv[1]
    scores = analyse(path)
    top = [i for _, i in scores[:5]]
    print("Rows whose bill fits their settings worst (row, misfit score):")
    for s, i in scores[:5]:
        print(i, round(s, 3))
    if len(sys.argv) > 2:
        d = {i: s for s, i in scores}
        for a in sys.argv[2:]:
            try:
                k = int(a)
                print("row", k, "score", round(d.get(k, float("nan")), 3))
            except ValueError:
                pass
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
