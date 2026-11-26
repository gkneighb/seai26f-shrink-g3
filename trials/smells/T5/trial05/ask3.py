import sys
from ezr import csv, same, adds


def load(path):
    it = csv(path)
    header = [str(h) for h in next(it)]
    rows = [r for r in it if len(r) == len(header)]
    return header, rows


def differ(a, b, goals):
    """DIFFERENT if any goal's values differ between the two groups."""
    if len(a) < 2 or len(b) < 2:
        return False
    for g in goals:
        xs = sorted(r[g] for r in a if isinstance(r[g], (int, float)))
        ys = sorted(r[g] for r in b if isinstance(r[g], (int, float)))
        if len(xs) < 2 or len(ys) < 2:
            continue
        if not same(xs, ys):
            return True
    return False


def rate(rows, g):
    v = [r[g] for r in rows if isinstance(r[g], (int, float))]
    return sum(v) / len(v) if v else float("nan")


def main():
    path = sys.argv[1]
    header, rows = load(path)
    if len(sys.argv) > 2:
        idx = [int(x) for x in sys.argv[2:]]
        rows = [rows[i] for i in idx if 0 <= i < len(rows)]
    goals = [header.index("Is_LM+"), header.index("Is_FE+")]
    loc = header.index("LOC_method")

    long_ = [r for r in rows if isinstance(r[loc], (int, float)) and r[loc] > 50]
    short = [r for r in rows if isinstance(r[loc], (int, float)) and r[loc] <= 50]
    named = "DIFFERENT" if differ(long_, short, goals) else "SAME"

    print("LOC>50: n=%d, LOC<=50: n=%d" % (len(long_), len(short)))
    for g in goals:
        print("%s: rate LOC>50 = %.3f, LOC<=50 = %.3f" %
              (header[g], rate(long_, g), rate(short, g)))
    print("Long-vs-short methods: %s" % named)

    coin = "SAME"
    if "coin" in header:
        c = header.index("coin")
        h = [r for r in rows if r[c] == "heads"]
        t = [r for r in rows if r[c] == "tails"]
        coin = "DIFFERENT" if differ(h, t, goals) else "SAME"
        print("coin check: heads n=%d, tails n=%d -> %s" % (len(h), len(t), coin))

    import json
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
