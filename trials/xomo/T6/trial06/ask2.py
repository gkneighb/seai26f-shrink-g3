import sys, json
from ezr import Tbl, csv


def predict(tbl, row, train, k=5):
    ys = tbl.cols.y
    if not train:
        return {c.name: round(c.mid(), 4) for c in ys}
    near = sorted(((tbl.distx(row, r), i) for i, r in enumerate(train)))[:k]
    out = {}
    for c in ys:
        num = den = 0.0
        for d, i in near:
            w = 1.0 / (d + 1e-3)
            num += w * train[i][c.at]
            den += w
        out[c.name] = round(num / den, 4)
    return out


def main(path, picks=None):
    tbl = Tbl(csv(path))
    rows = tbl.rows
    ys = tbl.cols.y
    if picks:
        targets = [int(p) for p in picks]
    else:
        targets = [i for i, r in enumerate(rows)
                   if all(r[c.at] == "?" for c in ys)]
    tset = set(targets)
    train = [r for i, r in enumerate(rows)
             if i not in tset and all(r[c.at] != "?" for c in ys)]
    guesses = {}
    print("Guesses for %d unscored plans (k-nearest labelled plans, %d in pool)"
          % (len(targets), len(train)))
    for i in targets:
        g = predict(tbl, rows[i], train)
        guesses[str(i)] = g
        print("row %d: %s" % (i, ", ".join("%s=%s" % kv for kv in g.items())))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
