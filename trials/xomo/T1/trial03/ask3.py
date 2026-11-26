import csv
import json
import math
import sys


def load(path, rows_sel=None):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        header = [h.strip() for h in header]
        data = [r for r in rd if r]
    if rows_sel is not None:
        data = [data[i] for i in rows_sel if 0 <= i < len(data)]
    return header, data


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return float("nan")
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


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
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = r
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    r1 = sum(r for r, (v, g) in zip(ranks, allv) if g == 0)
    u1 = r1 - n1 * (n1 + 1) / 2
    mu = n1 * n2 / 2
    var = n1 * n2 / 12 * ((N + 1) - tie_term / (N * (N - 1))) if N > 1 else 0
    delta = 2 * u1 / (n1 * n2) - 1
    if var <= 0:
        return 1.0, delta
    z = (abs(u1 - mu) - 0.5) / math.sqrt(var)
    z = max(z, 0)
    p = math.erfc(z / math.sqrt(2))
    return p, delta


def verdict(a, b):
    p, d = mann_whitney(a, b)
    return ("DIFFERENT" if (p < 0.05 and abs(d) >= 0.147) else "SAME"), p, d


def analyse(header, data):
    idx = {h: i for i, h in enumerate(header)}
    ri = idx["RISKS-"]
    si = idx["SCED"]
    out = {}
    recs = []
    for r in data:
        if len(r) <= max(ri, si):
            continue
        risk = num(r[ri].strip())
        sced = num(r[si].strip())
        if risk is None or sced is None:
            continue
        recs.append((r, sced, risk))
    med = median([s for _, s, _ in recs])
    hi = [k for _, s, k in recs if s > med]
    lo = [k for _, s, k in recs if s <= med]
    v, p, d = verdict(hi, lo)
    out["named"] = v
    print("SCED median: %g" % med)
    print("Relaxed half (SCED > median): n=%d, median risk=%.3g" % (len(hi), median(hi)))
    print("Other rows: n=%d, median risk=%.3g" % (len(lo), median(lo)))
    print("Mann-Whitney p=%.4g, Cliff's delta=%.3f" % (p, d))
    if v == "DIFFERENT":
        print("Relaxed plans differ in risk (%s)." %
              ("lower" if median(hi) < median(lo) else "higher or not lower"))
    else:
        print("No real difference in risk: the folklore is not supported.")
    if "coin" in idx:
        ci = idx["coin"]
        h = [k for r, _, k in recs if len(r) > ci and r[ci].strip().lower() == "heads"]
        t = [k for r, _, k in recs if len(r) > ci and r[ci].strip().lower() == "tails"]
        cv, cp, cd = verdict(h, t)
        out["coin"] = cv
        print("Coin check: p=%.4g, delta=%.3f -> %s" % (cp, cd, cv))
    else:
        out["coin"] = "SAME"
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    sel = None
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for part in a.replace(",", " ").split():
                try:
                    sel.append(int(part))
                except ValueError:
                    pass
    header, data = load(sys.argv[1], sel)
    out = analyse(header, data)
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
