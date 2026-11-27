import sys, json
from ezr import csv, Tbl, Tree


def refit(header, seen):
    tbl = Tbl([header] + seen)
    tree = Tree(tbl, tbl.rows)
    preds = sorted(tree.leaf(tbl, r) for r in tbl.rows)
    thr = preds[len(preds) // 4]
    return tbl, tree, thr


def run(path):
    data = list(csv(path))
    header, rows = data[0], data[1:]
    warm, every = 20, 10
    seen, flagged = [], []
    tbl = tree = thr = None
    for i, row in enumerate(rows):
        if i >= warm:
            if tree is None or i % every == 0:
                tbl, tree, thr = refit(header, seen)
            if tree.leaf(tbl, row) <= thr:
                flagged.append(i)
        seen.append(row)  # goals become known after the decision
    print("Flagged %d of %d arriving rows as likely worst offenders: %s"
          % (len(flagged), len(rows), flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
