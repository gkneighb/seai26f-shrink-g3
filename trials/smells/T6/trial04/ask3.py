import sys, json
from ezr import Tbl, csv, same


def ys_of(t, rows):
    out = []
    for r in rows:
        if all(isinstance(r[c.at], (int, float)) and not isinstance(r[c.at], bool)
               for c in t.cols.y):
            out.append(t.disty(r))
    return sorted(out)


def verdict(a, b):
    if len(a) < 2 or len(b) < 2:
        return "SAME"
    return "SAME" if same(a, b) else "DIFFERENT"


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def main(file, picks=None):
    t = Tbl(csv(file))
    names = t.cols.names
    loc = names.index("LOC_method")
    rows = t.rows
    long_ = [r for r in rows if isinstance(r[loc], (int, float)) and r[loc] > 50]
    short = [r for r in rows if isinstance(r[loc], (int, float)) and r[loc] <= 50]
    a, b = ys_of(t, long_), ys_of(t, short)
    named = verdict(a, b)
    print("LOC_method > 50: %d rows, mean distance to smelly %.3f" % (len(a), mean(a)))
    print("LOC_method <= 50: %d rows, mean distance to smelly %.3f" % (len(b), mean(b)))
    print("Over-50 vs rest: %s" % named)
    coin = "SAME"
    if "coin" in names:
        ci = names.index("coin")
        h = ys_of(t, [r for r in rows if r[ci] == "heads"])
        tl = ys_of(t, [r for r in rows if r[ci] == "tails"])
        coin = verdict(h, tl)
        print("Check, coin heads vs tails: %s" % coin)
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0])
