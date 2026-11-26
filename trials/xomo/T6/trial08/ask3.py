import sys, json
from statistics import median
from ezr import Tbl, csv, same, adds


def col(t, name):
    return t.cols.names.index(name)


def compare(xs, ys):
    xs, ys = sorted(xs), sorted(ys)
    if len(xs) < 2 or len(ys) < 2:
        return "SAME", None
    ok = same(xs, ys)
    return ("SAME" if ok else "DIFFERENT"), (adds(xs).mid(), adds(ys).mid())


def main(path):
    t = Tbl(csv(path))
    rows = t.rows
    ri = col(t, "RISKS-")
    si = col(t, "SCED")
    ci = col(t, "coin")

    sv = [r[si] for r in rows if r[si] != "?"]
    med = median(sv)
    hi = [r[ri] for r in rows if r[si] != "?" and r[si] > med and r[ri] != "?"]
    lo = [r[ri] for r in rows if r[si] != "?" and r[si] <= med and r[ri] != "?"]
    named, m1 = compare(hi, lo)

    h = [r[ri] for r in rows if r[ci] == "heads" and r[ri] != "?"]
    tl = [r[ri] for r in rows if r[ci] == "tails" and r[ri] != "?"]
    coin, m2 = compare(h, tl)

    print("SCED median:", med)
    print("Relaxed (SCED > median): n=%d, Rows below/at median: n=%d" % (len(hi), len(lo)))
    if m1:
        print("Mean RISKS- relaxed: %.4f, other: %.4f" % m1)
    print("Relaxed vs other on RISKS-:", named)
    if m2:
        print("Check coin heads mean %.4f vs tails mean %.4f" % m2)
    print("Coin check:", coin)
    if named == "DIFFERENT":
        print("The relaxed-schedule plans really differ in risk.")
    else:
        print("No real difference in risk: the gap is noise, i.e. folklore.")
    return {"named": named, "coin": coin}


if __name__ == "__main__":
    res = main(sys.argv[1])
    print("RESULT " + json.dumps(res))
