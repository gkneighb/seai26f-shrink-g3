import sys
from ezr import csv, Tbl, Tree


def build(header, hist):
    tbl = Tbl([header] + [list(r) for r in hist])
    tree = Tree(tbl, tbl.rows)
    preds = sorted(tree.leaf(tbl, r) for r in tbl.rows)
    thr = preds[max(0, int(0.3 * len(preds)) - 1)]
    return tbl, tree, thr


def run(path):
    rows = list(csv(path))
    header, data = rows[0], rows[1:]
    ycols = [i for i, n in enumerate(header) if n.endswith(("+", "-"))]
    hist, flagged = [], []
    model = None
    last = 0
    warm, every = 16, 8
    for idx, row in enumerate(data):
        # decide before looking at goals
        if model is None and len(hist) >= warm:
            model = build(header, hist)
            last = len(hist)
        if model:
            tbl, tree, thr = model
            try:
                p = tree.leaf(tbl, row)
                if p <= thr:
                    flagged.append(idx)
            except Exception:
                pass
        # now the goals arrive
        if all(row[i] != "?" for i in ycols):
            hist.append(row)
            if model and len(hist) - last >= every:
                try:
                    model = build(header, hist)
                    last = len(hist)
                except Exception:
                    pass
    print("rows seen: %d, flagged as likely cheap: %d" % (len(data), len(flagged)))
    print("flagged rows:", flagged)
    print("RESULT " + __import__("json").dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
