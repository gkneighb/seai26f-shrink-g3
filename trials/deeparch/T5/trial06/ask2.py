import sys, json
from ezr import Tbl, Tree, csv, TINY


def predict(tbl, train, row, y):
    at = y.at
    f = lambda r: r[at]
    vals = [r[at] for r in train]
    if not vals:
        return 0
    tree = Tree(tbl, train, Y=f)
    tp = tree.leaf(tbl, row)
    near = sorted(train, key=lambda r: tbl.distx(row, r))[:5]
    ws = [1 / (tbl.distx(row, r) + 0.05) for r in near]
    kp = sum(w * r[at] for w, r in zip(ws, near)) / sum(ws)
    return 0.5 * tp + 0.5 * kp


def main(file, wanted=None):
    tbl = Tbl(csv(file))
    ys = tbl.cols.y
    rows = tbl.rows
    if wanted:
        targets = [i for i in wanted if 0 <= i < len(rows)]
    else:
        targets = [i for i, r in enumerate(rows)
                   if all(r[y.at] == "?" for y in ys)]
    tset = set(targets)
    guesses = {}
    for i in targets:
        out = {}
        for y in ys:
            train = [r for j, r in enumerate(rows)
                     if j not in tset and r[y.at] != "?"]
            out[y.name] = predict(tbl, train, rows[i], y)
        guesses[str(i)] = out
    for k, v in guesses.items():
        print("row", k, "predicted:",
              ", ".join("%s=%.4g" % (n, x) for n, x in v.items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    wanted = [int(a) for a in sys.argv[2:]] or None
    main(sys.argv[1], wanted)
