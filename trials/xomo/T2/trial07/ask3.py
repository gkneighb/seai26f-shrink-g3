import sys
import json
import math
from ask1 import load


def tofloat(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def median(v):
    v = sorted(v)
    n = len(v)
    if n == 0:
        return None
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2.0


def mann_whitney(a, b):
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 1.0, 0.0
    allv = sorted([(x, 0) for x in a] + [(x, 1) for x in b])
    N = len(allv)
    ranks = [0.0] * N
    tie_term = 0.0
    i = 0
    while i < N:
        j = i
        while j + 1 < N and allv[j + 1][0] == allv[i][0]:
            j += 1
        r = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[k] = r
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    r1 = sum(r for r, (_, g) in zip(ranks, allv) if g == 0)
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    var = n1 * n2 / 12.0 * ((N + 1) - tie_term / (N * (N - 1))) if N > 1 else 0
    delta = 2.0 * u1 / (n1 * n2) - 1.0
    if var <= 0:
        return 1.0, delta
    z = (abs(u1 - mu) - 0.5) / math.sqrt(var)
    z = max(z, 0.0)
    p = math.erfc(z / math.sqrt(2))
    return p, delta


def compare(a, b):
    if len(a) < 2 or len(b) < 2:
        return "SAME", 1.0, 0.0
    p, d = mann_whitney(a, b)
    verdict = "DIFFERENT" if (p < 0.05 and abs(d) >= 0.147) else "SAME"
    return verdict, p, d


def analyse(header, rows):
    ri = header.index("RISKS-")
    out = {}
    risks = [tofloat(r[ri]) if ri < len(r) else None for r in rows]

    if "SCED" in header:
        si = header.index("SCED")
        sc = [tofloat(r[si]) if si < len(r) else None for r in rows]
        med = median([x for x in sc if x is not None])
        A, B = [], []
        for s, k in zip(sc, risks):
            if k is None:
                continue
            if s is not None and s > med:
                A.append(k)
            else:
                B.append(k)
        v, p, d = compare(A, B)
        out["named"] = (v, p, d, len(A), len(B), median(A), median(B), med)
    else:
        out["named"] = ("SAME", 1.0, 0.0, 0, 0, None, None, None)

    if "coin" in header:
        ci = header.index("coin")
        H, T = [], []
        for r, k in zip(rows, risks):
            if k is None or ci >= len(r):
                continue
            c = r[ci].lower()
            if c == "heads":
                H.append(k)
            elif c == "tails":
                T.append(k)
        v, p, d = compare(H, T)
        out["coin"] = (v, p, d, len(H), len(T), median(H), median(T), None)
    else:
        out["coin"] = ("SAME", 1.0, 0.0, 0, 0, None, None, None)
    return out


def main():
    header, rows = load(sys.argv[1])
    res = analyse(header, rows)
    v, p, d, n1, n2, m1, m2, med = res["named"]
    print("Relaxed schedule (SCED above median %s) vs the rest, on RISKS- only" % med)
    print("  relaxed: n=%d median risk=%s; others: n=%d median risk=%s" % (n1, m1, n2, m2))
    print("  Mann-Whitney p=%.4f, Cliff's delta=%.3f -> %s" % (p, d, v))
    if v == "DIFFERENT":
        print("  The groups really differ; relaxed plans have %s risk." % ("lower" if d < 0 else "higher"))
    else:
        print("  Any gap is within noise; 'relaxed is safer' is not supported.")
    v2, p2, d2, h, t, mh, mt, _ = res["coin"]
    print("Check, coin heads vs tails: n=%d/%d, p=%.4f, delta=%.3f -> %s" % (h, t, p2, d2, v2))
    print("RESULT " + json.dumps({"named": v, "coin": v2}))


if __name__ == "__main__":
    main()
