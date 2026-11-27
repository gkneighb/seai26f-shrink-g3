import sys, json
from statistics import median
from ezr import Tbl, csv, same, cohen, cliffs, ks


def load(path):
    return Tbl(csv(path))


def col_at(t, name):
    for c in t.cols.all:
        if c.name == name:
            return c.at
    return None


def compare(a, b):
    a, b = sorted(a), sorted(b)
    if not a or not b:
        return "SAME", None
    ok = same(a, b)
    stats = {"cohen": round(cohen(a, b), 3),
             "cliffs": round(cliffs(a, b), 3),
             "ks": round(ks(a, b), 3)}
    return ("SAME" if ok else "DIFFERENT"), stats


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def analyse(t):
    s = col_at(t, "SCED")
    r = col_at(t, "RISKS-")
    k = col_at(t, "coin")
    rows = [row for row in t.rows if row[r] != "?"]
    out = {}
    sv = [row[s] for row in rows if row[s] != "?"]
    med = median(sv) if sv else 0
    hi = [row[r] for row in rows if row[s] != "?" and row[s] > med]
    lo = [row[r] for row in rows if row[s] != "?" and row[s] <= med]
    out["named"] = (compare(hi, lo), med, hi, lo)
    if k is not None:
        h = [row[r] for row in rows if row[k] == "heads"]
        tl = [row[r] for row in rows if row[k] != "heads"]
        out["coin"] = (compare(h, tl), None, h, tl)
    else:
        out["coin"] = (("SAME", None), None, [], [])
    return out


def main(argv):
    t = load(argv[1])
    res = analyse(t)
    (nv, ns), med, hi, lo = res["named"]
    print("Relaxed schedule (SCED > median %s): %d plans, mean RISKS- %.3f"
          % (med, len(hi), mean(hi)))
    print("All other plans: %d plans, mean RISKS- %.3f" % (len(lo), mean(lo)))
    print("Verdict on RISKS-: %s %s" % (nv, ns or ""))
    if nv == "SAME":
        print("The gap is noise: 'relaxed is safer' looks like folklore.")
    else:
        print("The groups really differ in risk.")
    (cv, cs), _, h, tl = res["coin"]
    print("Check, coin heads (%d, mean %.3f) vs tails (%d, mean %.3f): %s %s"
          % (len(h), mean(h), len(tl), mean(tl), cv, cs or ""))
    print("RESULT " + json.dumps({"named": nv, "coin": cv}))


if __name__ == "__main__":
    main(sys.argv)
