import sys, json
from ezr import Tbl, Tree, csv, keysort


def run(path):
    src = csv(path)
    header = next(src)
    tbl = Tbl([header])
    tree, thr = None, None
    flagged = []
    warm, every = 20, 8
    for n, row in enumerate(src):
        # decide before goals are used
        if tree is not None:
            try:
                p = tree.leaf(tbl, row)
                if p <= thr:
                    flagged.append(n)
            except Exception:
                pass
        # then learn from the row, goals included
        tbl.add(row)
        m = len(tbl.rows)
        if m >= warm and (tree is None or m % every == 0):
            try:
                tree = Tree(tbl, list(tbl.rows))
                preds = sorted(tree.leaf(tbl, r) for r in tbl.rows)
                thr = preds[len(preds) // 4]
            except Exception:
                tree = None
    return flagged


def main():
    flagged = run(sys.argv[1])
    print("Flagged %d rows as likely worst offenders (best quarter by goals):" % len(flagged))
    print(flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
