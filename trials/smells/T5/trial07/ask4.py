import sys
from ezr import csv, Tbl, Tree


def fit(header, hist):
    tbl = Tbl([header] + hist)
    tree = Tree(tbl, tbl.rows)
    preds = sorted(tree.leaf(tbl, r) for r in hist)
    thr = preds[len(preds) // 4]
    return tbl, tree, thr


def run(path):
    rows = list(csv(path))
    header, data = rows[0], rows[1:]
    ycols = [i for i, n in enumerate(header) if n.endswith(("+", "-"))]
    hist, flagged = [], []
    model, last_fit = None, 0
    warm = 30
    for i, r in enumerate(data):
        n = len(hist)
        if n >= warm and (model is None or n - last_fit >= max(25, n // 10)):
            model = fit(header, hist)
            last_fit = n
        if model is not None:
            tbl, tree, thr = model
            if tree.leaf(tbl, r) <= thr:
                flagged.append(i)
        if all(r[j] != "?" for j in ycols):
            hist.append(r)
    print("rows seen: %d, flagged: %d" % (len(data), len(flagged)))
    print("flagged rows:", flagged)
    import json
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
