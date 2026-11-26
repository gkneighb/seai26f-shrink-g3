import sys, json
from ezr import Tbl, csv


def load(file):
    rows = list(csv(file))
    rows[0] = ["dataX" if h == "DATA" else h for h in rows[0]]
    return Tbl(rows)


def known(tbl, r):
    return all(r[y.at] != "?" for y in tbl.cols.y)


def guess(tbl, train, row, k=5):
    ds = sorted(((tbl.distx(row, r), j) for j, r in enumerate(train)))[:k]
    out = {}
    ws = [1.0 / (d + 1e-3) for d, _ in ds]
    for y in tbl.cols.y:
        v = sum(w * train[j][y.at] for w, (_, j) in zip(ws, ds)) / sum(ws)
        out[y.name] = round(v, 4)
    return out


def main(argv):
    tbl = load(argv[0])
    asked = {int(a) for a in argv[1:]}
    targets = [i for i, r in enumerate(tbl.rows)
               if i in asked or all(r[y.at] == "?" for y in tbl.cols.y)]
    tset = set(targets)
    train = [r for i, r in enumerate(tbl.rows)
             if i not in tset and known(tbl, r)]
    guesses = {}
    for i in targets:
        if train:
            guesses[str(i)] = guess(tbl, train, tbl.rows[i])
        else:
            guesses[str(i)] = {y.name: 0 for y in tbl.cols.y}
        print("row", i, guesses[str(i)])
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv[1:])
