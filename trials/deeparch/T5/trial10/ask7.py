import sys, json
from ezr import csv, Tbl, srand, the


def main(path):
    src = list(csv(path))
    header, data = src[0], src[1:]
    ycols = [i for i, n in enumerate(header) if n.endswith(("+", "-"))]
    xcols = [i for i, n in enumerate(header)
             if not n.endswith(("+", "-", "!")) and not n.endswith("X")]
    truth = {}
    hidden = []
    for r in data:
        key = tuple(r[i] for i in xcols)
        truth.setdefault(key, [r[i] for i in ycols])
        h = list(r)
        for i in ycols:
            h[i] = "?"
        hidden.append(h)
    srand(the.seed)
    tbl = Tbl([header] + hidden)
    tbl.model = lambda xs, ny: truth[tuple(xs)]
    idx = {id(r): i for i, r in enumerate(tbl.rows)}
    lab = tbl.acquirer(12)
    lab = lab[:12]
    labelled = [idx[id(r)] for r in lab]
    picks = list(labelled)
    print("Run these setups (row numbers, best first):", picks)
    for r in lab:
        print(idx[id(r)], [r[i] for i in ycols])
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
