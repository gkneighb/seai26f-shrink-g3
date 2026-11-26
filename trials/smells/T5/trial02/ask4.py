import sys, json
from ezr import csv, Tbl, Tree


def run(path, warm=20, every=20):
    src = csv(path)
    header = next(src)
    tbl = Tbl([header])
    tree = None
    thr = None
    flagged = []
    n = 0
    for idx, row in enumerate(src):
        if len(row) != len(header):
            continue
        # decide before adding row (goals unseen)
        if n >= warm and tree is not None and thr is not None:
            if tree.leaf(tbl, row) <= thr:
                flagged.append(idx)
        tbl.add(row)
        n += 1
        if n >= warm and (n - warm) % every == 0:
            rows = tbl.rows
            tree = Tree(tbl, rows)
            preds = sorted(tree.leaf(tbl, r) for r in rows)
            thr = preds[max(0, len(preds) // 4 - 1)]
            ys = sorted(tbl.disty(r) for r in rows)
            med = ys[len(ys) // 2]
            if thr >= med:
                thr = med - 1e-9
    return flagged


def main():
    path = sys.argv[1]
    flagged = run(path)
    print("Flagged %d rows as likely worst offenders (LM+/FE+ smells)." % len(flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
