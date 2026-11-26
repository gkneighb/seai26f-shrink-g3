import sys, json
from ezr import Tbl, csv


def is_unlabeled(t, r):
    return all(r[c.at] == "?" for c in t.cols.y)


def guess(t, row, train, k=5):
    ds = sorted(((t.distx(row, r), j) for j, r in enumerate(train)))[:k]
    ws = [1.0 / (d + 1e-3) for d, _ in ds]
    out = {}
    for c in t.cols.y:
        vals = [(w, train[j][c.at]) for w, (d, j) in zip(ws, ds)
                if isinstance(train[j][c.at], (int, float))]
        if vals:
            s = sum(w for w, _ in vals)
            out[c.name] = sum(w * v for w, v in vals) / s
        else:
            out[c.name] = c.mid()
    return out


def main(path, extra):
    t = Tbl(csv(path))
    rows = t.rows
    if extra:
        targets = [int(x) for x in extra if x.lstrip("-").isdigit()]
    else:
        targets = [i for i, r in enumerate(rows) if is_unlabeled(t, r)]
    tset = set(targets)
    train = [r for i, r in enumerate(rows)
             if i not in tset and not is_unlabeled(t, r)]
    guesses = {}
    for i in targets:
        if not train:
            g = {c.name: 0 for c in t.cols.y}
        else:
            g = guess(t, rows[i], train)
        guesses[str(i)] = {k: round(v, 4) for k, v in g.items()}
        print("Row", i, "guess:", guesses[str(i)])
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
