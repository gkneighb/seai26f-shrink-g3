import sys, json
from ezr import Tbl, csv, same, cohen, cliffs, ks


def split(t, col, pred):
    y = t.cols.y[0].at
    a, b = [], []
    for r in t.rows:
        if r[y] == "?" or r[col] == "?":
            continue
        (a if pred(r[col]) else b).append(r[y])
    return sorted(a), sorted(b)


def verdict(a, b):
    if not a or not b:
        return "SAME", None
    ok = same(a, b)
    return ("SAME" if ok else "DIFFERENT"), (cohen(a, b), cliffs(a, b), ks(a, b))


def med(v):
    return v[len(v) // 2] if v else None


def report(label, a, b, names):
    v, st = verdict(a, b)
    print("%s: %s (n=%d, median bill %s) vs %s (n=%d, median bill %s)"
          % (label, names[0], len(a), med(a), names[1], len(b), med(b)))
    if st:
        print("  cohen=%.3f cliffs=%.3f ks=%.3f -> %s" % (st + (v,)))
    else:
        print("  not enough data -> %s" % v)
    return v


def main(path, picks=None):
    t = Tbl(csv(path))
    names = t.cols.names
    bs = names.index("batch_size")
    a, b = split(t, bs, lambda x: x == 1)
    named = report("batch_size", a, b, ("batch_size=1", "other"))
    coin = "SAME"
    if "coin" in names:
        c = names.index("coin")
        h, tl = split(t, c, lambda x: x == "heads")
        coin = report("coin", h, tl, ("heads", "tails"))
    print("Answer: batch size %s the bill (batch_size=1 vs the rest)."
          % ("does change" if named == "DIFFERENT" else "does not clearly change"))
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
