import sys, json
from ezr import Tbl, csv


def load(path):
    return Tbl(csv(path))


def is_missing(tbl, row):
    return all(row[y.at] == "?" for y in tbl.cols.y)


def guess(tbl, row, train, k=5):
    ys = tbl.cols.y
    ds = sorted(((tbl.distx(row, r), j) for j, r in enumerate(train)),
                key=lambda p: (p[0], p[1]))[:k]
    out = {}
    for y in ys:
        num = den = 0.0
        for d, j in ds:
            v = train[j][y.at]
            if v == "?":
                continue
            w = 1.0 / (d + 1e-6)
            num += w * v
            den += w
        out[y.name] = (num / den) if den else y.mid()
    return out


def main():
    tbl = load(sys.argv[1])
    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:] if 0 <= int(a) < len(tbl.rows)]
    else:
        targets = [i for i, r in enumerate(tbl.rows) if is_missing(tbl, r)]
    tset = set(targets)
    train = [r for i, r in enumerate(tbl.rows)
             if i not in tset and not is_missing(tbl, r)]
    guesses = {}
    print("Guessed bills (nearest-neighbour on past runs, k=5)")
    for i in targets:
        g = guess(tbl, tbl.rows[i], train)
        guesses[str(i)] = g
        print("row %d: %s" % (i, ", ".join("%s=%.4g" % (k, v) for k, v in g.items())))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
