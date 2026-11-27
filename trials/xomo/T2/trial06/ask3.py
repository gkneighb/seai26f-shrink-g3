import sys
import json
import math

from ask1 import load, to_num


def ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    r = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def compare(a, b):
    """Mann-Whitney (tie-corrected normal approx) plus Cliff's delta."""
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 1.0, 0.0
    allv = a + b
    rk = ranks(allv)
    r1 = sum(rk[:n1])
    u1 = r1 - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    counts = {}
    for v in allv:
        counts[v] = counts.get(v, 0) + 1
    tie = sum(c ** 3 - c for c in counts.values())
    var = n1 * n2 / 12.0 * ((n + 1) - tie / (n * (n - 1)))
    delta = 2 * u1 / (n1 * n2) - 1
    if var <= 0:
        return 1.0, 0.0
    z = (u1 - n1 * n2 / 2.0) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    return p, delta


def verdict(a, b):
    p, delta = compare(a, b)
    return ("DIFFERENT" if (p < 0.05 and abs(delta) >= 0.147) else "SAME"), p, delta


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def analyse(path):
    header, rows = load(path)
    names = [h.strip() for h in header]
    ri = names.index("RISKS-")
    si = names.index("SCED")
    ci = names.index("coin") if "coin" in names else None

    def g(r, i):
        return to_num(r[i]) if i < len(r) else None

    sc = [g(r, si) for r in rows]
    med = median([v for v in sc if v is not None])
    hi, lo = [], []
    for r, s in zip(rows, sc):
        rv = g(r, ri)
        if rv is None or s is None:
            continue
        (hi if s > med else lo).append(rv)
    named = verdict(hi, lo)

    coin = ("SAME", 1.0, 0.0)
    if ci is not None:
        h, t = [], []
        for r in rows:
            rv = g(r, ri)
            if rv is None or ci >= len(r):
                continue
            c = r[ci].strip().lower()
            if c == "heads":
                h.append(rv)
            elif c == "tails":
                t.append(rv)
        coin = verdict(h, t)
    return med, hi, lo, named, coin


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    med, hi, lo, named, coin = analyse(sys.argv[1])
    print("SCED median = %g" % med)
    if hi and lo:
        print("Relaxed half (SCED > median): n=%d, mean RISKS- = %.3f, median = %.3f"
              % (len(hi), sum(hi) / len(hi), median(hi)))
        print("Other plans: n=%d, mean RISKS- = %.3f, median = %.3f"
              % (len(lo), sum(lo) / len(lo), median(lo)))
    print("Mann-Whitney p = %.4g, Cliff's delta = %.3f -> %s" % (named[1], named[2], named[0]))
    print("Check (coin heads vs tails): p = %.4g, delta = %.3f -> %s" % (coin[1], coin[2], coin[0]))
    if named[0] == "DIFFERENT":
        print("The relaxed-schedule plans really differ in risk.")
    else:
        print("Any gap in risk between relaxed and other plans is noise.")
    print("RESULT " + json.dumps({"named": named[0], "coin": coin[0]}))


if __name__ == "__main__":
    main()
