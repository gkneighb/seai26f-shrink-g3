import sys, json
from ezr import csv, Tbl, same, cohen, cliffs, ks


def load(path):
    return Tbl(csv(path))


def split(tbl, col_name, pred):
    names = tbl.cols.names
    if col_name not in names:
        return None, None
    at = names.index(col_name)
    y = tbl.cols.y[0]
    a, b = [], []
    for r in tbl.rows:
        v = r[y.at]
        if v == "?" or r[at] == "?":
            continue
        (a if pred(r[at]) else b).append(v)
    return sorted(a), sorted(b)


def verdict(a, b):
    if not a or not b or len(a) + len(b) < 3:
        return "SAME", None
    return ("SAME" if same(a, b) else "DIFFERENT"), (cohen(a, b), cliffs(a, b), ks(a, b))


def med(t):
    return t[len(t) // 2] if t else float("nan")


def report(label, a, b, v, stats):
    print("%s: n=%d vs n=%d, median bill %.4g vs %.4g" %
          (label, len(a or []), len(b or []), med(a or []), med(b or [])))
    if stats:
        print("  cohen d=%.3f  cliffs=%.3f  ks=%.3f  => %s" % (stats + (v,)))
    else:
        print("  not enough data => %s" % v)


def main(argv):
    tbl = load(argv[1])
    a, b = split(tbl, "batch_size", lambda x: x == 1)
    named, s1 = verdict(a, b) if a is not None else ("SAME", None)
    report("batch_size=1 vs others", a, b, named, s1)
    c, d = split(tbl, "coin", lambda x: x == "heads")
    coin, s2 = verdict(c, d) if c is not None else ("SAME", None)
    report("coin heads vs tails (check)", c, d, coin, s2)
    if named == "DIFFERENT":
        print("The data agrees: batch size 1 runs have a different bill.")
    else:
        print("The data does not show batch size 1 changing the bill beyond noise.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv)
