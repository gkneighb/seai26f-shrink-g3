import sys, json
from ezr import Tbl, Tree, Num, csv, the


def predict(tbl, train, row, g, tree, k=5):
    t = tree.leaf(tbl, row)
    near = sorted(train, key=lambda r: tbl.distx(r, row))[:k]
    knn = sum(r[g.at] for r in near) / len(near)
    return (t + knn) / 2


def main(file, picks):
    tbl = Tbl(csv(file))
    ys = tbl.cols.y
    rows = tbl.rows
    if picks:
        targets = [i for i in picks if 0 <= i < len(rows)]
    else:
        targets = [i for i, r in enumerate(rows)
                   if all(r[y.at] == "?" for y in ys)]
    tset = set(targets)
    guesses = {}
    models = []
    for g in ys:
        train = [r for i, r in enumerate(rows)
                 if i not in tset and r[g.at] != "?"]
        if not train:
            models.append((g, train, None))
            continue
        tree = Tree(tbl, train, Y=lambda r, g=g: r[g.at], acc=Num)
        models.append((g, train, tree))
    for i in targets:
        out = {}
        for g, train, tree in models:
            if tree is None:
                out[g.name] = 0
            else:
                out[g.name] = predict(tbl, train, rows[i], g, tree)
        guesses[str(i)] = out
    for i, o in guesses.items():
        print("row", i, "predicted:", {k: round(v, 4) for k, v in o.items()})
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    picks = [int(a) for a in sys.argv[2:]]
    main(sys.argv[1], picks)
