import sys
import json
import math

from ask1 import load


def num(v):
    try:
        return float(v.strip())
    except (ValueError, AttributeError):
        return None


def ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    rk = [0.0] * len(vals)
    i = 0
    ties = []
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            rk[order[k]] = avg
        ties.append(j - i + 1)
        i = j + 1
    return rk, ties


def compare(a, b):
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 1.0, 0.0
    allv = a + b
    rk, ties = ranks(allv)
    r1 = sum(rk[:n1])
    u1 = r1 - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    mu = n1 * n2 / 2.0
    tie_term = sum(t ** 3 - t for t in ties) / (n * (n - 1)) if n > 1 else 0
    var = n1 * n2 / 12.0 * ((n + 1) - tie_term)
    if var <= 0:
        return 1.0, 0.0
    z = (u1 - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    delta = 2 * u1 / (n1 * n2) - 1
    return p, delta


def verdict(a, b):
    p, delta = compare(a, b)
    diff = p < 0.05 and abs(delta) >= 0.147
    return ("DIFFERENT" if diff else "SAME"), p, delta


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    header, rows = load(sys.argv[1])
    ri = header.index("RISKS-")
    si = header.index("SCED") if "SCED" in header else None

    def risk(r):
        return num(r[ri]) if ri < len(r) else None

    named = "SAME"
    if si is not None:
        sc = [num(r[si]) if si < len(r) else None for r in rows]
        med = median([x for x in sc if x is not None])
        hi, lo = [], []
        for r, s in zip(rows, sc):
            k = risk(r)
            if s is None or k is None:
                continue
            (hi if s > med else lo).append(k)
        named, p, d = verdict(hi, lo)
        print("SCED median = %g" % med)
        print("Relaxed half (SCED > median): n=%d, mean RISKS=%.3f, median=%.3f" %
              (len(hi), mean(hi), median(hi)))
        print("Other rows: n=%d, mean RISKS=%.3f, median=%.3f" %
              (len(lo), mean(lo), median(lo)))
        print("Mann-Whitney p=%.4f, Cliff's delta=%.3f -> %s" % (p, d, named))
        if named == "DIFFERENT":
            print("The groups really differ in risk (%s risk for relaxed plans)." %
                  ("lower" if mean(hi) < mean(lo) else "higher"))
        else:
            print("Any gap in risk is within noise; the claim looks like folklore.")

    coin = "SAME"
    if "coin" in header:
        ci = header.index("coin")
        h, t = [], []
        for r in rows:
            k = risk(r)
            if k is None or ci >= len(r):
                continue
            c = r[ci].strip().lower()
            if c == "heads":
                h.append(k)
            elif c == "tails":
                t.append(k)
        coin, p, d = verdict(h, t)
        print("Check, coin heads vs tails: p=%.4f, delta=%.3f -> %s" % (p, d, coin))

    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
