import sys
from ezr import csv, Tbl, Tree


def run(path, picks=None):
    data = list(csv(path))
    header, rows = data[0], data[1:]
    order = picks if picks else list(range(len(rows)))
    tbl = Tbl([header])
    yat = tbl.cols.y[0].at
    ys, flagged = [], []
    tree, built_at = None, 0
    warm = 20
    for idx in order:
        row = rows[idx]
        n = len(tbl.rows)
        if n >= warm:
            if tree is None or n - built_at >= max(5, n // 10):
                tree = Tree(tbl, tbl.rows, Y=lambda r: r[yat])
                built_at = n
            thr = sorted(ys)[max(0, len(ys) // 4 - 1)]
            if tree.leaf(tbl, row) <= thr:
                flagged.append(idx)
        if row[yat] != "?":
            tbl.add(list(row))
            ys.append(row[yat])
    return flagged


def main():
    picks = [int(a) for a in sys.argv[2:]] or None
    flagged = run(sys.argv[1], picks)
    print("Flagged %d configs as likely cheap (predicted bill in the lowest quarter):" % len(flagged))
    print(flagged)
    import json
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
