import sys, json
from statistics import median
from ezr import Tbl, csv, same, cohen, cliffs, ks


def compare(a, b):
    a, b = sorted(a), sorted(b)
    if len(a) < 2 or len(b) < 2:
        return "SAME", None
    ok = same(a, b)
    stats = {"cohen": round(cohen(a, b), 4),
             "cliffs": round(cliffs(a, b), 4),
             "ks": round(ks(a, b), 4)}
    return ("SAME" if ok else "DIFFERENT"), stats


def main(path, rows_wanted=None):
    tbl = Tbl(csv(path))
    names = tbl.cols.names
    ri = names.index("RISKS-")
    si = names.index("SCED")
    ci = names.index("coin")
    rows = tbl.rows

    sced = [r[si] for r in rows if r[si] != "?"]
    med = median(sced)
    hi, lo = [], []
    heads, tails = [], []
    for r in rows:
        y = r[ri]
        if y == "?":
            continue
        if r[si] != "?" and r[si] > med:
            hi.append(y)
        else:
            lo.append(y)
        c = str(r[ci]).strip().lower()
        if c == "heads":
            heads.append(y)
        elif c == "tails":
            tails.append(y)

    named, ns = compare(hi, lo)
    coin, cs = compare(heads, tails)

    def mean(t):
        return sum(t) / len(t) if t else float("nan")

    print("SCED median = %s" % med)
    print("Relaxed half (SCED > median): n=%d, mean RISKS=%.3f" % (len(hi), mean(hi)))
    print("Other rows: n=%d, mean RISKS=%.3f" % (len(lo), mean(lo)))
    print("Verdict: %s %s" % (named, ns))
    if named == "DIFFERENT":
        print("The relaxed-schedule plans really do differ in risk.")
    else:
        print("Any gap in risk is noise; the folklore is not supported.")
    print("Check, coin heads (n=%d, mean %.3f) vs tails (n=%d, mean %.3f): %s %s"
          % (len(heads), mean(heads), len(tails), mean(tails), coin, cs))
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
