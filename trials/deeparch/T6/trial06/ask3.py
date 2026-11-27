import sys, json
from ezr import Tbl, csv, same, adds


def split(rows, ycol, test):
    a, b = [], []
    for r in rows:
        y = r[ycol]
        if y == "?":
            continue
        (a if test(r) else b).append(y)
    return sorted(a), sorted(b)


def verdict(a, b):
    if len(a) < 2 or len(b) < 2:
        return "SAME"
    return "SAME" if same(a, b) else "DIFFERENT"


def describe(label, a, b, v):
    print(label)
    for nm, g in (("group A", a), ("group B", b)):
        if g:
            s = adds(g)
            print("  %s: n=%d mean bill=%.4g sd=%.4g median=%.4g"
                  % (nm, len(g), s.mid(), s.div(), g[len(g) // 2]))
        else:
            print("  %s: empty" % nm)
    print("  verdict:", v)


def main(path, picks=None):
    t = Tbl(csv(path))
    names = t.cols.names
    y = t.cols.y[0].at
    bi = names.index("batch_size")
    a, b = split(t.rows, y, lambda r: r[bi] == 1)
    named = verdict(a, b)
    describe("batch_size == 1 (A) vs other batch sizes (B)", a, b, named)
    coin = "SAME"
    if "coin" in names:
        ci = names.index("coin")
        a2, b2 = split(t.rows, y, lambda r: r[ci] == "heads")
        coin = verdict(a2, b2)
        describe("coin heads (A) vs tails (B), sanity check", a2, b2, coin)
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
