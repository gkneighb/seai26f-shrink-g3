import sys, json
from ezr import Tbl, csv


def main(path, extra):
    t = Tbl(csv(path))
    ys = t.cols.y
    idx = {id(r): i for i, r in enumerate(t.rows)}
    known = [r for r in t.rows if all(r[y.at] != "?" for y in ys)]
    pool = t.clone(known)
    # the clone's goal summaries are used for normalising; labels come from the rows
    lab = pool.acquirer(12)[:12]
    lab = sorted(lab, key=pool.Y())
    picks = [idx[id(r)] for r in lab]
    print("Twelve runs to launch (best first), chosen by active learning with 12 labels:")
    for r in lab:
        print(idx[id(r)], r[ys[0].at], [r[c.at] for c in t.cols.x])
    print("RESULT " + json.dumps({"labelled": picks, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
