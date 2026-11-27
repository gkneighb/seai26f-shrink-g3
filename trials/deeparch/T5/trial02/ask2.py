import sys, json
from ezr import Tbl, csv


def load(path):
    return Tbl(csv(path))


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def spans(tbl, rows):
    out = {}
    for c in tbl.cols.x:
        vals = [r[c.at] for r in rows if is_num(r[c.at])]
        out[c.at] = (min(vals), max(vals)) if vals else (0, 0)
    return out


def dist(tbl, sp, a, b):
    d = 0.0
    for c in tbl.cols.x:
        x, y = a[c.at], b[c.at]
        if x == "?" or y == "?":
            g = 1.0
        elif is_num(x) and is_num(y):
            lo, hi = sp[c.at]
            g = abs(x - y) / (hi - lo) if hi > lo else 0.0
        else:
            g = 0.0 if x == y else 1.0
        d += g * g
    return d ** 0.5


def predict(tbl, train, row, ycol, sp, k=5):
    pool = [r for r in train if is_num(r[ycol.at])]
    if not pool:
        return None
    ds = sorted(((dist(tbl, sp, row, r), r[ycol.at]) for r in pool),
                key=lambda p: p[0])[:k]
    w = [1.0 / (d + 1e-3) for d, _ in ds]
    return sum(wi * v for wi, (_, v) in zip(w, ds)) / sum(w)


def main(argv):
    tbl = load(argv[0])
    ys = tbl.cols.y
    rows = tbl.rows
    if len(argv) > 1:
        targets = [int(a) for a in argv[1:]]
    else:
        targets = [i for i, r in enumerate(rows)
                   if all(r[y.at] == "?" for y in ys)]
    tset = set(targets)
    train = [r for i, r in enumerate(rows)
             if i not in tset and not all(r[y.at] == "?" for y in ys)]
    sp = spans(tbl, rows)
    guesses = {}
    for i in targets:
        g = {}
        for y in ys:
            p = predict(tbl, train, rows[i], y, sp)
            if p is not None:
                g[y.name] = p
        guesses[str(i)] = g
        print("row %d: predicted %s" % (
            i, ", ".join("%s=%.4g" % (k, v) for k, v in g.items())))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv[1:])
