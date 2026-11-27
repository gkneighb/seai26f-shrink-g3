import sys, json
from ezr import csv, Tbl


def load(path):
    return Tbl(csv(path))


def is_missing(tbl, r):
    return all(r[y.at] == "?" for y in tbl.cols.y)


def predict(tbl, train, row, k=5):
    ds = sorted(((tbl.distx(row, t), j) for j, t in enumerate(train)),
                key=lambda a: a)
    near = [(d, train[j]) for d, j in ds[:k]]
    out = {}
    for y in tbl.cols.y:
        num = den = 0.0
        for d, t in near:
            if t[y.at] == "?":
                continue
            w = 1.0 / (d + 1e-3)
            num += w * t[y.at]
            den += w
        out[y.name] = num / den if den else y.mu
    return out


def main(argv):
    tbl = load(argv[0])
    if len(argv) > 1:
        targets = [int(a) for a in argv[1:] if 0 <= int(a) < len(tbl.rows)]
    else:
        targets = [i for i, r in enumerate(tbl.rows) if is_missing(tbl, r)]
    tset = set(targets)
    train = [r for i, r in enumerate(tbl.rows)
             if i not in tset and not is_missing(tbl, r)
             and all(r[y.at] != "?" for y in tbl.cols.y)]
    guesses = {}
    for i in targets:
        g = predict(tbl, train, tbl.rows[i])
        guesses[str(i)] = {k: round(v, 6) for k, v in g.items()}
        print("row %d: guessed %s" % (
            i, ", ".join("%s=%.4g" % (k, v) for k, v in g.items())))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv[1:])
