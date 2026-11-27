import sys
sys.dont_write_bytecode = True
import json
from ezr import csv, Tbl, the, srand


def main(path):
    srand(the.seed)
    src = list(csv(path))
    header = list(src[0])
    data = [list(r) for r in src[1:]]
    names = [h + "X" if h == "DATA" else h for h in header]
    ycols = [i for i, h in enumerate(names) if h.endswith(("+", "-"))]
    xcols = [i for i, h in enumerate(names)
             if not h.endswith(("+", "-")) and not h.endswith("X")]

    truth = {}
    hidden = []
    for r in data:
        key = tuple(r[i] for i in xcols)
        truth.setdefault(key, [r[i] for i in ycols])
        for i in ycols:
            r[i] = "?"
        hidden.append(r)

    def model(xs, ny):
        return truth[tuple(xs)]

    tbl = Tbl([names] + hidden)
    tbl.model = model
    idx = {id(r): i for i, r in enumerate(tbl.rows)}
    lab = tbl.acquirer(min(12, len(tbl.rows)))
    picks = [idx[id(r)] for r in lab][:12]

    print("Send these %d plans (best first) for full cost review:" % len(picks))
    for p in picks:
        print("  row", p)
    print("RESULT " + json.dumps({"labelled": picks, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
