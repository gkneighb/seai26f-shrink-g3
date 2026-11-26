import sys, json
from ezr import csv, Tbl, some


def unknown_rows(t, given):
    ys = [c.at for c in t.cols.y]
    if given:
        return [i for i in given if 0 <= i < len(t.rows)]
    return [i for i, r in enumerate(t.rows)
            if all(r[a] == "?" for a in ys)]


def guess(t, row, train, k=7):
    ys = [c.at for c in t.cols.y]
    near = sorted(((t.distx(row, r), j) for j, r in enumerate(train)))[:k]
    out = {}
    for c in t.cols.y:
        vals = [train[j][c.at] for _, j in near
                if train[j][c.at] != "?"]
        out[c.name] = (sum(vals) / len(vals)) if vals else 0.0
    return out


def main(path, given):
    t = Tbl(csv(path))
    ys = [c.at for c in t.cols.y]
    unk = unknown_rows(t, given)
    uset = set(unk)
    train = [r for i, r in enumerate(t.rows)
             if i not in uset and all(r[a] != "?" for a in ys)]
    if len(train) > 2000:
        train = some(train, 2000)
    guesses = {}
    for i in unk:
        if not train:
            g = {c.name: 0.0 for c in t.cols.y}
        else:
            g = guess(t, t.rows[i], train)
        guesses[str(i)] = g
        print("row", i, " ".join("%s=%.2f" % (k, v) for k, v in g.items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv[1], [int(a) for a in sys.argv[2:]])
