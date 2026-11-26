import sys
import json
import math
from ask1 import load, to_num


def mann_whitney(a, b):
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 1.0, 0.0
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    N = len(allv)
    ranks = [0.0] * N
    tie_term = 0.0
    i = 0
    while i < N:
        j = i
        while j + 1 < N and allv[j + 1][0] == allv[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    r1 = sum(r for r, (v, g) in zip(ranks, allv) if g == 0)
    u1 = r1 - n1 * (n1 + 1) / 2.0
    delta = 2.0 * u1 / (n1 * n2) - 1.0
    var = n1 * n2 / 12.0 * ((N + 1) - tie_term / (N * (N - 1))) if N > 1 else 0
    if var <= 0:
        return 1.0, delta
    z = (u1 - n1 * n2 / 2.0) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    return p, delta


def verdict(a, b):
    p, delta = mann_whitney(a, b)
    diff = p < 0.05 and abs(delta) >= 0.147
    return ("DIFFERENT" if diff else "SAME"), p, delta


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def median(x):
    s = sorted(x)
    n = len(s)
    if not n:
        return float("nan")
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    ri = header.index("RISKS-")
    named, coin = "SAME", "SAME"

    def risk(r):
        return to_num(r[ri]) if ri < len(r) else None

    if "SCED" in header:
        si = header.index("SCED")
        sv = [to_num(r[si]) for r in data if si < len(r)]
        sv = [x for x in sv if x is not None]
        med = median(sv)
        hi, lo = [], []
        for r in data:
            s = to_num(r[si]) if si < len(r) else None
            k = risk(r)
            if s is None or k is None:
                continue
            (hi if s > med else lo).append(k)
        named, p, d = verdict(hi, lo)
        print("SCED median = %s" % med)
        print("Relaxed (SCED > median): n=%d mean risk=%.3f median=%.3f" % (len(hi), mean(hi), median(hi)))
        print("Others: n=%d mean risk=%.3f median=%.3f" % (len(lo), mean(lo), median(lo)))
        print("Mann-Whitney p=%.4g, Cliff's delta=%.3f -> %s" % (p, d, named))
        if named == "DIFFERENT":
            print("Relaxed-schedule plans carry %s risk." % ("lower" if mean(hi) < mean(lo) else "higher"))
        else:
            print("No real difference in risk: the folklore is not supported.")

    if "coin" in header:
        ci = header.index("coin")
        h, t = [], []
        for r in data:
            k = risk(r)
            if k is None or ci >= len(r):
                continue
            c = r[ci].lower()
            if c == "heads":
                h.append(k)
            elif c == "tails":
                t.append(k)
        coin, p, d = verdict(h, t)
        print("Check (coin): heads n=%d mean=%.3f, tails n=%d mean=%.3f, p=%.4g, delta=%.3f -> %s"
              % (len(h), mean(h), len(t), mean(t), p, d, coin))

    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
