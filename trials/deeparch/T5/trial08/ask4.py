import sys
from ezr import Tbl, Tree, csv


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def fit(names, prior):
    tbl = Tbl([names] + [list(r) for r in prior])
    tree = Tree(tbl, tbl.rows)
    ds = sorted(tbl.disty(r) for r in tbl.rows)
    thr = ds[int(0.3 * (len(ds) - 1))]
    return tbl, tree, thr


def run(path):
    names, rows = load(path)
    gi = len(names) - 1
    flagged = []
    prior = []
    model = None
    last_fit = 0
    warm, every = 20, 5
    for i, r in enumerate(rows):
        if len(prior) >= warm:
            if model is None or len(prior) - last_fit >= every:
                model = fit(names, prior)
                last_fit = len(prior)
            tbl, tree, thr = model
            pred = tree.leaf(tbl, list(r))
            if pred <= thr:
                flagged.append(i)
        if r[gi] != "?":
            prior.append(r)
    print("rows seen: %d, flagged as likely cheap: %d" % (len(rows), len(flagged)))
    print("flagged row numbers:", flagged)
    return flagged


def main():
    flagged = run(sys.argv[1])
    import json
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
