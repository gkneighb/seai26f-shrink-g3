import sys
from ezr import csv, Tbl, Tree


def run(file):
    src = csv(file)
    header = next(src)
    tbl = Tbl([header])
    flagged = []
    ys = []
    tree = None
    thresh = None
    last = 0
    for i, row in enumerate(src):
        n = len(tbl.rows)
        if n >= 12:
            if tree is None or n - last >= max(10, n // 10):
                rows = tbl.rows if n <= 600 else tbl.rows[-600:]
                ys = sorted(tbl.disty(r) for r in rows)
                thresh = ys[int(len(ys) * 0.3)]
                try:
                    tree = Tree(tbl, rows)
                except Exception:
                    tree = None
                last = n
            if tree is not None:
                try:
                    pred = tree.leaf(tbl, row)
                    if pred <= thresh:
                        flagged.append(i)
                except Exception:
                    pass
        tbl.add(row)
    return flagged


def main():
    flagged = run(sys.argv[1])
    print("Flagged %d rows as likely top-quarter plans" % len(flagged))
    import json
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
