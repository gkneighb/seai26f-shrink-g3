import sys, json
from ezr import csv, Tbl, Tree, keysort, srand, the


def main(path):
    srand(the.seed)
    data = list(csv(path))
    header, body = data[0], data[1:]
    ys = [j for j, n in enumerate(header) if n.endswith(("+", "-"))]
    truth = {}
    rows = []
    for r in body:
        key = tuple(v for j, v in enumerate(r) if j not in ys)
        truth.setdefault(key, [r[j] for j in ys])
        r = list(r)
        for j in ys:
            r[j] = "?"
        rows.append(r)
    tbl = Tbl([header] + rows)
    tbl.model = lambda xs, n: truth[tuple(xs)]
    lab = tbl.acquirer(10)
    idx = {id(r): i for i, r in enumerate(tbl.rows)}
    labelled = [idx[id(r)] for r in tbl.rows if r[ys[0]] != "?"]
    lab = keysort([r for r in tbl.rows if r[ys[0]] != "?"], tbl.Y())
    tree = Tree(tbl, lab)
    rest = [r for r in tbl.rows if r[ys[0]] == "?"]
    pred = keysort(rest, lambda r: tree.leaf(tbl, r))
    picks_rows = lab[:6] + pred[:6]
    if len(picks_rows) < 12:
        picks_rows += [r for r in lab[6:]][:12 - len(picks_rows)]
    picks = [idx[id(r)] for r in picks_rows][:12]
    print("Review these methods (row numbers, best first):", picks)
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
