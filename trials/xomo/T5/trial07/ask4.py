import sys
from ezr import csv, Tbl, Tree
import json


def run(file):
    src = list(csv(file))
    header, data = src[0], src[1:]
    seen = []
    flagged = []
    tree = tbl = None
    thresh = None
    last_fit = 0
    for idx, row in enumerate(data):
        # decide before seeing goals, using only earlier rows
        if len(seen) >= 12:
            n = len(seen)
            if tree is None or n - last_fit >= max(5, n // 10):
                tbl = Tbl([header] + [list(r) for r in seen])
                ys = sorted(tbl.disty(r) for r in tbl.rows)
                thresh = ys[len(ys) // 4]
                tree = Tree(tbl, tbl.rows)
                last_fit = n
            try:
                pred = tree.leaf(tbl, row)
                if pred <= thresh:
                    flagged.append(idx)
            except Exception:
                pass
        seen.append(row)
    print("rows seen: %d, flagged: %d" % (len(data), len(flagged)))
    print("flagged rows:", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
