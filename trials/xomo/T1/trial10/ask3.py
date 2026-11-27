import csv
import json
import math
import sys


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(path, rows=None):
    with open(path, newline="") as f:
        r = list(csv.reader(f))
    header = [h.strip() for h in r[0]]
    data = [x for x in r[1:] if x]
    if rows:
        data = [data[i] for i in rows if 0 <= i < len(data)]
    return header, data


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return float("nan")
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def mann_whitney(a, b):
    """Return (p-value, cliff's delta) using the normal approximation with tie correction."""
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 1.0, 0.0
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    n = len(allv)
    ranks = [0.0] * n
    tie_term = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and allv[j + 1][0] == allv[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    r1 = sum(ranks[k] for k in range(n) if allv[k][1] == 0)
    u1 = r1 - n1 * (n1 + 1) / 2
    mu = n1 * n2 / 2
    var = n1 * n2 / 12 * ((n + 1) - tie_term / (n * (n - 1))) if n > 1 else 0
    delta = (2 * u1 / (n1 * n2)) - 1
    if var <= 0:
        return 1.0, delta
    z = (abs(u1 - mu) - 0.5) / math.sqrt(var)
    z = max(z, 0)
    p = math.erfc(z / math.sqrt(2))
    return p, delta


def verdict(a, b):
    p, d = mann_whitney(a, b)
    diff = p < 0.05 and abs(d) >= 0.147
    return diff, p, d


def main():
    path = sys.argv[1]
    rows = [int(x) for x in sys.argv[2:] if x.lstrip("-").isdigit()] or None
    header, data = load(path, rows)
    idx = {h: i for i, h in enumerate(header)}
    si, ri = idx["SCED"], idx["RISKS-"]

    recs = []
    for row in data:
        s = num(row[si]) if si < len(row) else None
        r = num(row[ri]) if ri < len(row) else None
        coin = row[idx["coin"]].strip().lower() if "coin" in idx and idx["coin"] < len(row) else None
        recs.append((s, r, coin))

    med = median([s for s, r, c in recs if s is not None])
    hi = [r for s, r, c in recs if s is not None and r is not None and s > med]
    lo = [r for s, r, c in recs if s is not None and r is not None and s <= med]
    named, p, d = verdict(hi, lo)

    print("SCED median: %.4g" % med)
    print("Relaxed half (SCED > median): n=%d, median RISKS-=%.4g, mean=%.4g"
          % (len(hi), median(hi), sum(hi) / max(len(hi), 1)))
    print("Other rows: n=%d, median RISKS-=%.4g, mean=%.4g"
          % (len(lo), median(lo), sum(lo) / max(len(lo), 1)))
    print("Mann-Whitney p=%.4g, Cliff's delta=%.3f" % (p, d))
    if named:
        direction = "lower" if median(hi) < median(lo) or d < 0 else "higher"
        print("The groups really differ; relaxed-schedule plans tend to carry %s risk." % direction)
    else:
        print("No real difference in risk; the gap is within noise, so the claim looks like folklore.")

    coin_res = False
    if "coin" in idx:
        h = [r for s, r, c in recs if r is not None and c == "heads"]
        t = [r for s, r, c in recs if r is not None and c == "tails"]
        coin_res, cp, cd = verdict(h, t)
        print("Coin check: p=%.4g, delta=%.3f" % (cp, cd))

    out = {"named": "DIFFERENT" if named else "SAME",
           "coin": "DIFFERENT" if coin_res else "SAME"}
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
