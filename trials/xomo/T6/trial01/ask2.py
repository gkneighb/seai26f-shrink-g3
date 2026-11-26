import sys
import json
from ezr import Tbl, Num, csv


def usable_cols(tbl):
    out = []
    for c in tbl.cols.x:
        vals = [r[c.at] for r in tbl.rows if r[c.at] != "?"]
        if isinstance(c, Num):
            if all(isinstance(v, (int, float)) and not isinstance(v, bool)
                   for v in vals):
                out.append(c)
        else:
            out.append(c)
    return out


def dist(cols, a, b):
    d = 0.0
    for c in cols:
        d += c.dist(a[c.at], b[c.at]) ** 2
    return (d / (len(cols) or 1)) ** 0.5


def guess(tbl, k=5):
    ys = tbl.cols.y
    known, todo = [], []
    for i, r in enumerate(tbl.rows):
        vals = [r[y.at] for y in ys]
        if all(v == "?" for v in vals):
            todo.append(i)
        elif all(isinstance(v, (int, float)) for v in vals):
            known.append(r)
    cols = usable_cols(tbl)
    out = {}
    for i in todo:
        r = tbl.rows[i]
        if not known:
            out[str(i)] = {y.name: y.mid() for y in ys}
            continue
        near = sorted(known, key=lambda q: dist(cols, r, q))[:k]
        ws = [1.0 / (dist(cols, r, q) + 1e-3) for q in near]
        tot = sum(ws)
        out[str(i)] = {y.name: sum(w * q[y.at] for w, q in zip(ws, near)) / tot
                       for y in ys}
    return out


def main(path, picks=None):
    tbl = Tbl(csv(path))
    g = guess(tbl)
    print("Guessed goals (k-nearest labelled plans) for unlabelled rows:")
    for i, d in g.items():
        print(i, {k: round(v, 2) for k, v in d.items()})
    print("RESULT " + json.dumps({"guesses": g}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
