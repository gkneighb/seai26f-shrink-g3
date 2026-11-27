import sys
from ezr import csv, Tbl, Tree


def run(path):
    src = list(csv(path))
    tbl = Tbl([src[0]])
    rows = src[1:]
    flagged = []
    tree, thr, last = None, None, 0
    warm = 20
    for idx, row in enumerate(rows):
        n = len(tbl.rows)
        if n >= warm and (tree is None or n - last >= max(10, n // 10)):
            tree = Tree(tbl, list(tbl.rows))
            preds = sorted(tree.leaf(tbl, r) for r in tbl.rows)
            thr = preds[max(0, len(preds) // 4 - 1)]
            last = n
        if tree is not None:
            if tree.leaf(tbl, row) <= thr:
                flagged.append(idx)
        tbl.add(row)
    return flagged, len(rows)


def main():
    import json
    flagged, n = run(sys.argv[1])
    print("rows: %d, flagged: %d" % (n, len(flagged)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
