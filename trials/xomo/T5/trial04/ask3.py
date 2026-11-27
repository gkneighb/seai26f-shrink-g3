import sys, json
from statistics import median
from ezr import csv, same, cohen, cliffs, ks


def load(path, pick=None):
    rows = list(csv(path))
    head, body = rows[0], rows[1:]
    if pick:
        body = [body[i] for i in pick if 0 <= i < len(body)]
    return head, body


def verdict(a, b):
    if len(a) < 2 or len(b) < 2:
        return "SAME"
    a, b = sorted(a), sorted(b)
    return "SAME" if same(a, b) else "DIFFERENT"


def goal(rows, at, idx):
    return [r[at] for r in rows if r[at] != "?" and idx(r)]


def main(argv):
    path = argv[1]
    pick = [int(x) for x in argv[2:]] if len(argv) > 2 else None
    head, body = load(path, pick)
    ri = head.index("RISKS-")
    si = head.index("SCED")
    sv = sorted(r[si] for r in body if r[si] != "?")
    med = median(sv)
    hi = [r[ri] for r in body if r[si] != "?" and r[si] > med and r[ri] != "?"]
    lo = [r[ri] for r in body if r[si] != "?" and r[si] <= med and r[ri] != "?"]
    named = verdict(hi, lo)
    print("SCED median = %s" % med)
    if hi and lo:
        print("Relaxed half (SCED > median): n=%d, median risk=%.3f, mean=%.3f"
              % (len(hi), median(hi), sum(hi) / len(hi)))
        print("Other rows: n=%d, median risk=%.3f, mean=%.3f"
              % (len(lo), median(lo), sum(lo) / len(lo)))
    if len(hi) > 1 and len(lo) > 1:
        a, b = sorted(hi), sorted(lo)
        print("cohen=%.3f cliffs=%.3f ks=%.3f" % (cohen(a, b), cliffs(a, b), ks(a, b)))
    if named == "DIFFERENT":
        better = "lower" if median(hi) < median(lo) else "higher"
        print("Relaxed schedules really differ in risk (%s risk)." % better)
    else:
        print("No real difference in risk: the relaxed-schedule claim looks like folklore.")
    coin = "SAME"
    if "coin" in head:
        ci = head.index("coin")
        h = [r[ri] for r in body if r[ci] == "heads" and r[ri] != "?"]
        t = [r[ri] for r in body if r[ci] == "tails" and r[ri] != "?"]
        coin = verdict(h, t)
        print("Check (coin heads vs tails): %s" % coin)
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv)
