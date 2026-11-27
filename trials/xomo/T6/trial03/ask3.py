import sys
import json
from ezr import Tbl, csv, same, show, adds


def load(path):
    return Tbl(csv(path))


def col(tbl, name):
    return tbl.cols.names.index(name)


def compare(a, b):
    if len(a) < 2 or len(b) < 2:
        return "SAME"
    return "SAME" if same(sorted(a), sorted(b)) else "DIFFERENT"


def analyse(tbl):
    ri = col(tbl, "RISKS-")
    si = col(tbl, "SCED")
    rows = [r for r in tbl.rows if r[ri] != "?"]
    sv = sorted(r[si] for r in tbl.rows if r[si] != "?")
    med = sv[len(sv) // 2]
    hi = [r[ri] for r in rows if r[si] != "?" and r[si] > med]
    lo = [r[ri] for r in rows if r[si] != "?" and r[si] <= med]
    named = compare(hi, lo)
    coin = "SAME"
    cinfo = None
    if "coin" in tbl.cols.names:
        ci = col(tbl, "coin")
        h = [r[ri] for r in rows if r[ci] == "heads"]
        t = [r[ri] for r in rows if r[ci] == "tails"]
        coin = compare(h, t)
        cinfo = (h, t)
    return named, coin, med, hi, lo, cinfo


def describe(label_a, a, label_b, b):
    if not a or not b:
        print("%s: n=%d, %s: n=%d (too few to compare)" % (label_a, len(a), label_b, len(b)))
        return
    x, y = adds(a), adds(b)
    print("%s: n=%d mean risk=%s | %s: n=%d mean risk=%s"
          % (label_a, x.n, show(x.mu), label_b, y.n, show(y.mu)))


def main(argv):
    tbl = load(argv[1])
    named, coin, med, hi, lo, cinfo = analyse(tbl)
    print("SCED median = %s" % show(med))
    describe("relaxed (SCED > median)", hi, "other rows", lo)
    print("Relaxed vs other plans on RISKS-: %s" % named)
    if named == "DIFFERENT":
        print("The gap is real (effect size, rank and cdf tests all flag it).")
    else:
        print("Any gap in risk is within noise; the 'relaxed is safer' claim is not supported.")
    if cinfo:
        describe("coin=heads", cinfo[0], "coin=tails", cinfo[1])
        print("Coin check: %s" % coin)
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv)
