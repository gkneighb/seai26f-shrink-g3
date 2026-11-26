import sys, json
from ezr import Tbl, csv, Num


def load(file):
    return Tbl(csv(file))


def numeric(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def spans(tbl):
    out = {}
    for c in tbl.cols.x:
        vs = [r[c.at] for r in tbl.rows if numeric(r[c.at])]
        out[c.at] = (min(vs), max(vs)) if vs else (0, 1)
    return out


def dist(tbl, sp, a, b):
    d = 0.0
    for c in tbl.cols.x:
        x, y = a[c.at], b[c.at]
        if x == "?" or y == "?":
            d += 1
        elif numeric(x) and numeric(y):
            lo, hi = sp[c.at]
            d += abs(x - y) / ((hi - lo) or 1)
        else:
            d += 0 if x == y else 1
    return d


def guess(tbl, sp, known, row, k=4):
    near = sorted(((dist(tbl, sp, row, r), r) for r in known),
                  key=lambda t: t[0])[:k]
    out = {}
    for y in tbl.cols.y:
        num = den = 0.0
        for d, r in near:
            w = 1.0 / (d + 0.05)
            num += w * r[y.at]
            den += w
        out[y.name] = num / den if den else y.mid()
    return out


def main(file, wanted=None):
    tbl = load(file)
    ys = tbl.cols.y
    unknown, known = [], []
    for i, r in enumerate(tbl.rows):
        if all(r[y.at] == "?" for y in ys):
            unknown.append(i)
        elif all(r[y.at] != "?" for y in ys):
            known.append(r)
    if wanted:
        unknown = [i for i in wanted if 0 <= i < len(tbl.rows)]
    sp = spans(tbl)
    guesses = {}
    for i in unknown:
        g = guess(tbl, sp, known, tbl.rows[i])
        guesses[str(i)] = g
        print("row %d: predicted %s" % (
            i, ", ".join("%s=%.4g" % (k, v) for k, v in g.items())))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    args = sys.argv[1:]
    rows = [int(a) for a in args[1:]] if len(args) > 1 else None
    main(args[0], rows)
