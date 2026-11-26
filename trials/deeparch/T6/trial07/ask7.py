import sys, json
from ezr import Tbl, csv, srand, the


def main(path, picks):
    srand(the.seed)
    tbl = Tbl(csv(path))
    idx = {id(r): i for i, r in enumerate(tbl.rows)}
    nlab = 8
    lab = tbl.acquirer(nlab)          # only these rows' goals are looked at
    lab = lab[:12]
    labelled = [idx[id(r)] for r in lab]
    seen = set(labelled)
    best = lab[0]
    rest = [r for r in tbl.rows if idx[id(r)] not in seen]
    rest.sort(key=lambda r: tbl.distx(r, best))
    extra = rest[:12 - len(lab)]
    order = [idx[id(r)] for r in lab] + [idx[id(r)] for r in extra]
    ycol = tbl.cols.y[0]
    print("Looked at the bills of %d rows: %s" % (len(labelled), labelled))
    print("Best seen: row %d, bill=%s" % (order[0], best[ycol.at]))
    print("Recommended 12 runs (best first): %s" % order)
    print("RESULT " + json.dumps({"labelled": labelled, "picks": order}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
