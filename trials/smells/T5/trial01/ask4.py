import sys, json
from ezr import csv, Tbl, Tree


def run(path):
    src = list(csv(path))
    header, rows = src[0], src[1:]
    seen = []
    tree = None
    tbl = None
    thr = None
    flagged = []
    warm, every = 40, 25
    for i, row in enumerate(rows):
        # decide before looking at this row's goals
        if tree is not None:
            p = tree.leaf(tbl, row)
            if p <= thr:
                flagged.append(i)
        seen.append(row)
        n = len(seen)
        if n >= warm and (tree is None or n % every == 0):
            tbl = Tbl([header] + [list(r) for r in seen])
            tree = Tree(tbl, tbl.rows)
            preds = sorted(tree.leaf(tbl, r) for r in tbl.rows)
            thr = preds[max(0, len(preds) // 4 - 1)]
    return flagged, len(rows)


def main():
    flagged, n = run(sys.argv[1])
    print("rows: %d, flagged: %d" % (n, len(flagged)))
    print("flagged rows (predicted worst offenders):", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
