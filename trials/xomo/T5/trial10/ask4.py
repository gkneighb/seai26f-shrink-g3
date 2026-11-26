import sys
from ezr import csv, Tbl, Tree, keysort
import json


def build(header, rows):
    t = Tbl([header] + [list(r) for r in rows])
    ys = sorted(t.disty(r) for r in t.rows)
    return t, ys


def run(path):
    src = list(csv(path))
    header = [h for h in src[0]]
    header = ["DATAX" if h == "DATA" else h for h in header]
    data = src[1:]
    flagged = []
    tbl = tree = None
    thr = None
    last_fit = 0
    for i, row in enumerate(data):
        if i >= 12 and (tree is None or i - last_fit >= 8):
            hist = data[:i]
            try:
                tbl, ys = build(header, hist)
                tree = Tree(tbl, tbl.rows)
                thr = ys[int(len(ys) * 0.3)]
                last_fit = i
            except Exception:
                tree = None
        if tree is not None:
            try:
                if tree.leaf(tbl, row) <= thr:
                    flagged.append(i)
            except Exception:
                pass
    print("Flagged %d of %d plans as likely top-quarter: %s"
          % (len(flagged), len(data), flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
