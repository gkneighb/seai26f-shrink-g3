import sys
from ezr import csv, Tbl, Tree, srand, the

def main(path):
    src = list(csv(path))
    header, data = src[0], src[1:]
    ycols = [i for i, n in enumerate(header) if n.endswith(("+", "-"))]
    xcols = [i for i, n in enumerate(header) if i not in ycols]
    hidden = {}
    rows = []
    for r in data:
        key = tuple(r[i] for i in xcols)
        hidden.setdefault(key, [r[i] for i in ycols])
        b = list(r)
        for i in ycols:
            b[i] = "?"
        rows.append(b)
    srand(the.seed)
    tbl = Tbl([header] + rows)
    # the x columns passed to model are tbl.cols.x, in header order
    xat = [c.at for c in tbl.cols.x]
    hidden = {}
    for r in data:
        hidden.setdefault(tuple(r[i] for i in xat), [r[i] for i in ycols])
    tbl.model = lambda xs, ny: hidden[tuple(xs)]
    lab = tbl.acquirer(12)
    yat = ycols[0]
    labelled_ids = {id(r) for r in lab if r[yat] != "?"}
    tree = Tree(tbl, lab)
    scored = []
    for i, r in enumerate(tbl.rows):
        if id(r) in labelled_ids:
            s = tbl.disty(r)
        else:
            s = tree.leaf(tbl, r)
        scored.append((s, i))
    scored.sort()
    picks = [i for _, i in scored[:12]]
    labelled = [i for i, r in enumerate(tbl.rows) if id(r) in labelled_ids]
    print("Review these methods (row numbers), most suspect first:")
    print(picks)
    import json
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))

if __name__ == "__main__":
    main(sys.argv[1])
