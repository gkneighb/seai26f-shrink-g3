import sys, json
from ezr import Tbl, Tree, csv, Num


def predict_all(tbl, train, targets):
    out = {}
    ys = tbl.cols.y
    models = {}
    for y in ys:
        rows = [r for r in train if r[y.at] != "?"]
        if not rows:
            models[y.at] = None
            continue
        t = Tree(tbl, rows, lambda r, a=y.at: r[a])
        models[y.at] = (t, rows)
    for i in targets:
        row = tbl.rows[i]
        d = {}
        for y in ys:
            m = models[y.at]
            if m is None:
                d[y.name] = 0
                continue
            t, rows = m
            tv = t.leaf(tbl, row)
            near = sorted(rows, key=lambda r: tbl.distx(row, r))[:5]
            kv = sum(r[y.at] for r in near) / len(near)
            d[y.name] = (tv + kv) / 2
        out[str(i)] = d
    return out


def main():
    tbl = Tbl(csv(sys.argv[1]))
    ys = tbl.cols.y
    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:]]
    else:
        targets = [i for i, r in enumerate(tbl.rows)
                   if all(r[y.at] == "?" for y in ys)]
    tset = set(targets)
    train = [r for i, r in enumerate(tbl.rows) if i not in tset]
    guesses = predict_all(tbl, train, targets)
    for k, v in guesses.items():
        print("row", k, "predicted", {a: round(b, 4) for a, b in v.items()})
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
