import sys
from ezr import csv, Tbl, Tree


def run(file):
    src = csv(file)
    header = next(src)
    tbl = Tbl([header])
    ycol = tbl.cols.y[0].at
    flagged = []
    tree, thr = None, None
    warm, every = 16, 20
    seen = 0
    for n, row in enumerate(src):
        # decide before looking at goals
        if tree is not None and tree.leaf(tbl, row) <= thr:
            flagged.append(n)
        # then learn from the row, goals included
        if row[ycol] == "?":
            continue
        tbl.add(row)
        seen += 1
        if seen >= warm and seen % every == 0:
            rows = tbl.rows
            tree = Tree(tbl, rows)
            preds = sorted(tree.leaf(tbl, r) for r in rows)
            thr = preds[max(0, len(preds) // 4 - 1)]
    print("rows flagged as likely cheap: %d" % len(flagged))
    print("RESULT " + __import__("json").dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
