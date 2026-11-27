import sys
import json
from ezr import csv, same


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def compare(xs, ys):
    xs, ys = sorted(xs), sorted(ys)
    if len(xs) < 2 or len(ys) < 2:
        return "SAME"
    return "SAME" if same(xs, ys) else "DIFFERENT"


def median(v):
    s = sorted(v)
    return s[len(s) // 2]


def main(path):
    head, rows = load(path)
    ri = head.index("RISKS-")
    si = head.index("SCED")
    ok = [r for r in rows if r[ri] != "?"]

    sv = [r[si] for r in ok if r[si] != "?"]
    med = median(sv)
    hi = [r[ri] for r in ok if r[si] != "?" and r[si] > med]
    lo = [r[ri] for r in ok if r[si] != "?" and r[si] <= med]
    named = compare(hi, lo)

    coin = "SAME"
    if "coin" in head:
        ci = head.index("coin")
        h = [r[ri] for r in ok if r[ci] == "heads"]
        t = [r[ri] for r in ok if r[ci] == "tails"]
        coin = compare(h, t)

    mean = lambda v: sum(v) / len(v) if v else float("nan")
    print("SCED median: %s" % med)
    print("Relaxed (SCED > median): n=%d, mean risk=%.3f" % (len(hi), mean(hi)))
    print("Others: n=%d, mean risk=%.3f" % (len(lo), mean(lo)))
    if named == "DIFFERENT":
        print("The relaxed-schedule plans really differ in risk.")
    else:
        print("Any gap in risk between relaxed and other plans is noise.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv[1])
