import sys, json
from ezr import Tbl, csv


def guess(t, row, train, k=5):
    ds = sorted(((t.distx(row, r), i) for i, r in enumerate(train)))[:k]
    out = {}
    for y in t.cols.y:
        num = den = 0.0
        for d, i in ds:
            w = 1.0 / (d + 1e-6)
            num += w * train[i][y.at]
            den += w
        out[y.name] = num / den if den else y.mid()
    return out


def main(path, extra):
    t = Tbl(csv(path))
    rows = t.rows
    ys = t.cols.y
    if extra:
        targets = [int(a) for a in extra]
    else:
        targets = [i for i, r in enumerate(rows)
                   if all(r[y.at] == "?" for y in ys)]
    tset = set(targets)
    train = [r for i, r in enumerate(rows)
             if i not in tset and all(r[y.at] != "?" for y in ys)]
    guesses = {}
    print("Guessed bills (%s) for unlaunched configs:" % ys[0].name)
    for i in targets:
        g = guess(t, rows[i], train)
        guesses[str(i)] = g
        print("row", i, g)
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
