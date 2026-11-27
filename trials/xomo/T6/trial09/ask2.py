import sys, json
from ezr import Tbl, csv


def unknown(t, row):
    return all(row[c.at] == "?" for c in t.cols.y)


def known(t, row):
    return all(row[c.at] != "?" for c in t.cols.y)


def guess(t, row, train, k=5):
    ds = sorted(((t.distx(row, r), j) for j, r in enumerate(train)))[:k]
    ws = [1.0 / (d + 1e-3) for d, _ in ds]
    out = {}
    for c in t.cols.y:
        vals = [train[j][c.at] for _, j in ds]
        out[c.name] = sum(w * v for w, v in zip(ws, vals)) / sum(ws)
    return out


def main(path, args):
    t = Tbl(csv(path))
    rows = t.rows
    if args:
        targets = [int(a) for a in args if a.lstrip("-").isdigit()]
    else:
        targets = [i for i, r in enumerate(rows) if unknown(t, r)]
    tset = set(targets)
    train = [r for i, r in enumerate(rows) if i not in tset and known(t, r)]
    guesses = {}
    if train:
        for i in targets:
            g = guess(t, rows[i], train)
            guesses[str(i)] = {k: round(v, 4) for k, v in g.items()}
    print("Guessed goals (mean of the nearest costed plans) for rows without goals:")
    for i, g in guesses.items():
        print(i, g)
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
