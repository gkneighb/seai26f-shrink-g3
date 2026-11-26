import sys
import csv
import json
import math

import numpy as np


def load(path, only_rows=None):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    header = [h.strip() for h in header]
    if only_rows:
        rows = [rows[i] for i in only_rows if 0 <= i < len(rows)]
    return header, rows


def col(header, rows, name):
    if name not in header:
        return None
    i = header.index(name)
    return [r[i].strip() if i < len(r) else "?" for r in rows]


def avg_ranks(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    xs = x[order]
    i = 0
    n = len(x)
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return ranks


def compare(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 1.0, 0.0
    allv = np.concatenate([a, b])
    r = avg_ranks(allv)
    u1 = r[:n1].sum() - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    _, counts = np.unique(allv, return_counts=True)
    tie = (counts ** 3 - counts).sum()
    var = n1 * n2 / 12.0 * ((n + 1) - tie / (n * (n - 1)))
    if var <= 0:
        return 1.0, 0.0
    z = (u1 - n1 * n2 / 2.0) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    delta = 2 * u1 / (n1 * n2) - 1  # Cliff's delta
    return p, delta


def verdict(p, delta):
    return "DIFFERENT" if (p < 0.05 and abs(delta) >= 0.147) else "SAME"


def analyse(header, rows):
    risks = col(header, rows, "RISKS-")
    sced = col(header, rows, "SCED")
    out = {}

    def num(s):
        try:
            return float(s)
        except ValueError:
            return None

    rv = [num(s) for s in risks]
    sv = [num(s) for s in sced]
    ok = [i for i in range(len(rows)) if rv[i] is not None and sv[i] is not None]
    med = float(np.median([sv[i] for i in ok]))
    hi = [rv[i] for i in ok if sv[i] > med]
    lo = [rv[i] for i in ok if sv[i] <= med]
    p, d = compare(hi, lo)
    out["named"] = verdict(p, d)
    print("SCED median = %g" % med)
    print("Relaxed half (SCED > median): n=%d, median RISKS=%.3f, mean=%.3f" %
          (len(hi), np.median(hi), np.mean(hi)))
    print("Other rows: n=%d, median RISKS=%.3f, mean=%.3f" %
          (len(lo), np.median(lo), np.mean(lo)))
    print("Mann-Whitney p=%.4g, Cliff's delta=%.3f" % (p, d))
    if out["named"] == "DIFFERENT":
        if np.median(hi) < np.median(lo) or (d < 0):
            print("Answer: relaxed schedules really do carry less risk.")
        else:
            print("Answer: the groups differ, but relaxed schedules do NOT carry less risk.")
    else:
        print("Answer: no real difference in risk; the 'relaxed is safer' idea looks like folklore.")

    coin = col(header, rows, "coin")
    if coin is None:
        out["coin"] = "SAME"
    else:
        h = [rv[i] for i in range(len(rows)) if rv[i] is not None and coin[i].lower() == "heads"]
        t = [rv[i] for i in range(len(rows)) if rv[i] is not None and coin[i].lower() == "tails"]
        p2, d2 = compare(h, t)
        out["coin"] = verdict(p2, d2)
        print("Check (coin heads vs tails): p=%.4g, Cliff's delta=%.3f -> %s" %
              (p2, d2, out["coin"]))
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    only = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, rows = load(sys.argv[1], only)
    out = analyse(header, rows)
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
