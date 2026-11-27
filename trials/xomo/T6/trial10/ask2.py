import sys, json
from ezr import Tbl, csv


def is_unknown(tbl, r):
    return all(r[y.at] == "?" for y in tbl.cols.y)


def guess(tbl, target, train, k=5):
    ds = sorted(((tbl.distx(target, r), j) for j, r in enumerate(train)))[:k]
    out = {}
    for y in tbl.cols.y:
        if not ds:
            out[y.name] = 0
            continue
        ws = [1.0 / (d + 1e-3) for d, _ in ds]
        vs = [train[j][y.at] for _, j in ds]
        out[y.name] = round(sum(w * v for w, v in zip(ws, vs)) / sum(ws), 4)
    return out


def main(path, rows_wanted=None):
    tbl = Tbl(csv(path))
    if rows_wanted:
        targets = [int(x) for x in rows_wanted]
    else:
        targets = [i for i, r in enumerate(tbl.rows) if is_unknown(tbl, r)]
    tset = set(targets)
    train = [r for i, r in enumerate(tbl.rows)
             if i not in tset and not any(r[y.at] == "?" for y in tbl.cols.y)]
    guesses = {}
    for i in targets:
        if 0 <= i < len(tbl.rows):
            guesses[str(i)] = guess(tbl, tbl.rows[i], train)
    print("Guessed goals (k-nearest labelled rows) for %d unlabelled plans:" % len(guesses))
    for i, g in guesses.items():
        print("row %s: %s" % (i, g))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
