import sys, json
from ezr import csv, same


def load(path, only=None):
    it = csv(path)
    header = [str(h).strip() for h in next(it)]
    rows = list(it)
    if only:
        rows = [rows[i] for i in only if 0 <= i < len(rows)]
    return header, rows


def compare(a, b):
    a = sorted(a)
    b = sorted(b)
    if len(a) < 2 or len(b) < 2:
        return "SAME"
    return "SAME" if same(a, b) else "DIFFERENT"


def med(t):
    t = sorted(t)
    return t[len(t) // 2]


def analyse(path, only=None):
    header, rows = load(path, only)
    ri = header.index("RISKS-")
    si = header.index("SCED")
    out = {}
    good = [r for r in rows if r[ri] != "?" and r[si] != "?"]
    m = med([r[si] for r in good])
    hi = [r[ri] for r in good if r[si] > m]
    lo = [r[ri] for r in good if r[si] <= m]
    out["named"] = compare(hi, lo)
    print("SCED median = %s" % m)
    if hi and lo:
        print("RISKS- median, relaxed schedule (SCED > median): %s (n=%d)" % (med(hi), len(hi)))
        print("RISKS- median, other rows: %s (n=%d)" % (med(lo), len(lo)))
    if out["named"] == "DIFFERENT":
        print("Relaxed-schedule plans differ in risk from the rest.")
        if hi and lo:
            print("Lower risk in relaxed half." if med(hi) < med(lo)
                  else "Relaxed half does not carry lower risk.")
    else:
        print("No real difference in risk: the 'relaxed is safer' claim looks like folklore.")
    if "coin" in header:
        ci = header.index("coin")
        h = [r[ri] for r in rows if r[ri] != "?" and r[ci] == "heads"]
        t = [r[ri] for r in rows if r[ri] != "?" and r[ci] == "tails"]
        out["coin"] = compare(h, t)
        print("Check (coin heads vs tails): %s" % out["coin"])
    else:
        out["coin"] = "SAME"
    return out


def main():
    path = sys.argv[1]
    only = [int(x) for x in sys.argv[2:]] or None
    out = analyse(path, only)
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
