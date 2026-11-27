import sys, json
from ezr import csv, same


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def verdict(a, b):
    a = sorted(a)
    b = sorted(b)
    if len(a) < 2 or len(b) < 2:
        return "SAME"
    return "SAME" if same(a, b) else "DIFFERENT"


def analyse(path):
    rows = list(csv(path))
    names, rows = rows[0], rows[1:]
    ri = names.index("RISKS-")
    si = names.index("SCED")
    scv = sorted(r[si] for r in rows if isnum(r[si]))
    med = scv[len(scv) // 2]
    hi, lo = [], []
    for r in rows:
        if not isnum(r[ri]):
            continue
        if isnum(r[si]) and r[si] > med:
            hi.append(r[ri])
        else:
            lo.append(r[ri])
    named = verdict(hi, lo)
    coin = "SAME"
    if "coin" in names:
        ci = names.index("coin")
        h = [r[ri] for r in rows if isnum(r[ri]) and r[ci] == "heads"]
        t = [r[ri] for r in rows if isnum(r[ri]) and r[ci] == "tails"]
        coin = verdict(h, t)
    return med, hi, lo, named, coin


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def main(path, picks=None):
    med, hi, lo, named, coin = analyse(path)
    print("SCED median = %s" % med)
    print("Rows with SCED above median: n=%d, mean RISKS-=%.3f" % (len(hi), mean(hi)))
    print("All other rows: n=%d, mean RISKS-=%.3f" % (len(lo), mean(lo)))
    print("Relaxed vs other schedule on risk: %s" % named)
    print("Coin check (heads vs tails): %s" % coin)
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
