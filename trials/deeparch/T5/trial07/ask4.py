import sys, json
from ezr import csv, Tbl, Tree, keysort


def run(file):
    src = csv(file)
    header = next(src)
    rows = list(src)
    seen = Tbl([header])
    tree, thr, last = None, None, 0
    flagged = []
    warm, gap = 20, 10
    for i, row in enumerate(rows):
        # decide before seeing the goal
        if tree is not None:
            try:
                if tree.leaf(seen, row) <= thr:
                    flagged.append(i)
            except Exception:
                pass
        seen.add(row)
        n = len(seen.rows)
        if n >= warm and n - last >= gap:
            last = n
            try:
                tree = Tree(seen, list(seen.rows))
                preds = sorted(tree.leaf(seen, r) for r in seen.rows)
                thr = preds[max(0, int(len(preds) * 0.25) - 1)]
            except Exception:
                tree = None
    return flagged


def main():
    flagged = run(sys.argv[1])
    print("Flagged %d configs as likely cheap (best quarter by bill)." % len(flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
