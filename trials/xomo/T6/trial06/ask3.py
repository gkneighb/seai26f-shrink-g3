import sys, json
from ezr import Tbl, csv, same


def split_test(a, b):
    a, b = sorted(a), sorted(b)
    if not a or not b:
        return "SAME"
    return "SAME" if same(a, b) else "DIFFERENT"


def median(v):
    s = sorted(v)
    return s[len(s) // 2]


def main(path, picks=None):
    tbl = Tbl(csv(path))
    names = tbl.cols.names
    rows = tbl.rows
    ri = names.index("RISKS-")
    si = names.index("SCED")
    ci = names.index("coin") if "coin" in names else None

    valid = [r for r in rows if r[ri] != "?"]
    sv = [r[si] for r in valid if r[si] != "?"]
    med = median(sv)
    hi = [r[ri] for r in valid if r[si] != "?" and r[si] > med]
    lo = [r[ri] for r in valid if r[si] != "?" and r[si] <= med]
    named = split_test(hi, lo)

    def mean(v):
        return sum(v) / len(v) if v else float("nan")

    print("SCED median = %s" % med)
    print("RISKS- for SCED above median: n=%d mean=%.3f" % (len(hi), mean(hi)))
    print("RISKS- for SCED at/below median: n=%d mean=%.3f" % (len(lo), mean(lo)))
    print("Relaxed vs. other plans: %s" % named)

    coin = "SAME"
    if ci is not None:
        h = [r[ri] for r in valid if r[ci] == "heads"]
        t = [r[ri] for r in valid if r[ci] == "tails"]
        coin = split_test(h, t)
        print("Coin check: heads n=%d mean=%.3f, tails n=%d mean=%.3f -> %s"
              % (len(h), mean(h), len(t), mean(t), coin))
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
