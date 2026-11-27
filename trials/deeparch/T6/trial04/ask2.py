import sys, json
from ezr import csv, Tbl
from ask1 import load


def labelled(tbl, r):
    return all(r[y.at] != "?" for y in tbl.cols.y)


def predict(tbl, row, pool, k=5):
    ys = tbl.cols.y
    if not pool:
        return {y.name: 0 for y in ys}
    ds = sorted(((tbl.distx(row, r), j) for j, r in enumerate(pool)),
                key=lambda p: (p[0], p[1]))[:k]
    ws = [1.0 / (d + 1e-3) for d, _ in ds]
    out = {}
    for y in ys:
        num = sum(w * pool[j][y.at] for w, (_, j) in zip(ws, ds))
        out[y.name] = num / sum(ws)
    return out


def main(argv):
    tbl = load(argv[1])
    given = [int(a) for a in argv[2:]] if len(argv) > 2 else None
    if given is None:
        targets = [i for i, r in enumerate(tbl.rows) if not labelled(tbl, r)]
    else:
        targets = [i for i in given if 0 <= i < len(tbl.rows)]
    known = [(i, r) for i, r in enumerate(tbl.rows) if labelled(tbl, r)]
    guesses = {}
    print("Guessed bills (k-nearest-neighbour over %d past runs)" % len(known))
    for i in targets:
        pool = [r for j, r in known if j != i]
        g = predict(tbl, tbl.rows[i], pool)
        guesses[str(i)] = g
        print("row %d: " % i + ", ".join("%s~%.4g" % (k, v) for k, v in g.items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv)
