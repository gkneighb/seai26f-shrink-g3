import sys, json
from ezr import csv, Tbl


def load(path):
    return list(csv(path))


def is_missing(row, ys):
    return all(row[c.at] == "?" for c in ys)


def knn_guess(tbl, train, row, k=5):
    ds = sorted(((tbl.distx(row, r), j) for j, r in enumerate(train)),
                key=lambda t: t[0])[:k]
    out = {}
    for y in tbl.cols.y:
        num = den = 0.0
        for d, j in ds:
            v = train[j][y.at]
            if v == "?":
                continue
            w = 1.0 / (d + 1e-3)
            num += w * v
            den += w
        out[y.name] = round(num / den, 4) if den else 0
    return out


def main(path, picks):
    rows = load(path)
    header, data = rows[0], rows[1:]
    probe = Tbl([header])
    ys = probe.cols.y
    if picks:
        targets = [p for p in picks if 0 <= p < len(data)]
    else:
        targets = [i for i, r in enumerate(data) if is_missing(r, ys)]
    tset = set(targets)
    train = [r for i, r in enumerate(data)
             if i not in tset and not is_missing(r, ys)]
    tbl = Tbl([header] + train)
    guesses = {}
    for i in targets:
        guesses[str(i)] = knn_guess(tbl, train, data[i])
        print("row", i, guesses[str(i)])
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    picks = [int(a) for a in sys.argv[2:]]
    main(sys.argv[1], picks)
