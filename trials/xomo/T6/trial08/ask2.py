import sys, json
from ezr import Tbl, csv

K = 5


def unknown(t, row):
    return all(row[c.at] == "?" for c in t.cols.y)


def guess(t, row, labelled):
    ds = sorted(((t.distx(row, r), j) for j, r in enumerate(labelled)))[:K]
    out = {}
    for c in t.cols.y:
        if not ds:
            out[c.name] = c.mid()
            continue
        ws = [(1.0 / (d + 1e-3), labelled[j][c.at]) for d, j in ds]
        tot = sum(w for w, _ in ws)
        out[c.name] = round(sum(w * v for w, v in ws) / tot, 4)
    return out


def main(path, targets=None):
    t = Tbl(csv(path))
    rows = t.rows
    if targets is None:
        targets = [i for i, r in enumerate(rows) if unknown(t, r)]
    tset = set(targets)
    labelled = [r for i, r in enumerate(rows)
                if i not in tset and not unknown(t, r)]
    guesses = {}
    for i in targets:
        g = guess(t, rows[i], labelled)
        guesses[str(i)] = g
        print("Row", i, "guessed goals:", g)
    return guesses


if __name__ == "__main__":
    tg = [int(a) for a in sys.argv[2:]] or None
    g = main(sys.argv[1], tg)
    print("RESULT " + json.dumps({"guesses": g}))
