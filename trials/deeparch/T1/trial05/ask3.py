import csv
import json
import math
import statistics
import sys


def load(path, rows_sel=None):
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        out = []
        for i, row in enumerate(r):
            if rows_sel is not None and i not in rows_sel:
                continue
            out.append(row)
    return out


def num(s):
    try:
        if s is None or s.strip() == "?" or s.strip() == "":
            return None
        return float(s)
    except ValueError:
        return None


def mwu_p(a, b):
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 1.0
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    n = len(allv)
    ranks = [0.0] * n
    tie = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and allv[j + 1][0] == allv[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        t = j - i + 1
        tie += t**3 - t
        i = j + 1
    r1 = sum(ranks[k] for k in range(n) if allv[k][1] == 0)
    u = r1 - n1 * (n1 + 1) / 2
    mu = n1 * n2 / 2
    var = n1 * n2 / 12 * ((n + 1) - tie / (n * (n - 1)))
    if var <= 0:
        return 1.0
    z = (u - mu) / math.sqrt(var)
    return math.erfc(abs(z) / math.sqrt(2))


def compare(label, ga, gb, na, nb):
    p = mwu_p(ga, gb)
    print(f"{label}: {na} n={len(ga)} mean={statistics.mean(ga) if ga else float('nan'):.4g} "
          f"median={statistics.median(ga) if ga else float('nan'):.4g}; "
          f"{nb} n={len(gb)} mean={statistics.mean(gb) if gb else float('nan'):.4g} "
          f"median={statistics.median(gb) if gb else float('nan'):.4g}; p={p:.4g}")
    return "DIFFERENT" if p < 0.01 else "SAME"


def main():
    path = sys.argv[1]
    sel = None
    if len(sys.argv) > 2:
        sel = set(int(x) for x in sys.argv[2:])
    data = load(path, sel)
    goal = "Aws-theano-"
    a, b = [], []
    ca, cb = [], []
    for row in data:
        y = num(row.get(goal))
        if y is None:
            continue
        bs = num(row.get("batch_size"))
        if bs is not None:
            (a if bs == 1 else b).append(y)
        c = (row.get("coin") or "").strip().lower()
        if c == "heads":
            ca.append(y)
        elif c == "tails":
            cb.append(y)
    named = compare("batch_size", a, b, "batch=1", "others")
    coin = compare("coin", ca, cb, "heads", "tails") if (ca and cb) else "SAME"
    if named == "DIFFERENT":
        lower = statistics.mean(a) < statistics.mean(b)
        print("The data agree: batch size 1 rows have a significantly "
              + ("lower" if lower else "higher") + " bill than the other rows.")
    else:
        print("The data do not show a real difference in bill for batch size 1 vs the rest.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
