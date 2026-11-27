import csv
import json
import math
import sys


def load(path, picks=None):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if r]
    if picks:
        data = [data[i] for i in picks if 0 <= i < len(data)]
    return header, data


def num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return float("nan")
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def mannwhitney(a, b):
    """Return (p-value, cliff's delta) using the normal approximation with tie correction."""
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 1.0, 0.0
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    n = n1 + n2
    ranks = [0.0] * n
    tie_term = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and allv[j + 1][0] == allv[i][0]:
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
    var = n1 * n2 / 12 * ((n + 1) - tie_term / (n * (n - 1))) if n > 1 else 0
    delta = 2 * u1 / (n1 * n2) - 1
    if var <= 0:
        return 1.0, delta
    z = (abs(u1 - mu) - 0.5) / math.sqrt(var)
    z = max(z, 0)
    p = math.erfc(z / math.sqrt(2))
    return p, delta


def verdict(a, b):
    p, d = mannwhitney(a, b)
    different = p < 0.05 and abs(d) >= 0.147
    return ("DIFFERENT" if different else "SAME"), p, d


def analyse(path, picks=None):
    header, data = load(path, picks)
    idx = {h: i for i, h in enumerate(header)}
    ri = idx["RISKS-"]
    si = idx["SCED"]
    pairs = []
    for r in data:
        if len(r) < len(header):
            continue
        s, k = num(r[si]), num(r[ri])
        if s is None or k is None:
            continue
        pairs.append((s, k, r))
    med = median([p[0] for p in pairs])
    hi = [k for s, k, _ in pairs if s > med]
    lo = [k for s, k, _ in pairs if s <= med]
    named, p, d = verdict(hi, lo)

    print("SCED median: %g" % med)
    print("Relaxed schedule (SCED above median): n=%d, median risk=%.3f, mean=%.3f"
          % (len(hi), median(hi), sum(hi) / max(1, len(hi))))
    print("Other plans: n=%d, median risk=%.3f, mean=%.3f"
          % (len(lo), median(lo), sum(lo) / max(1, len(lo))))
    print("Mann-Whitney p=%.4g, Cliff's delta=%.3f" % (p, d))
    if named == "DIFFERENT":
        if median(hi) < median(lo) or (d < 0):
            print("Relaxed-schedule plans do carry measurably less risk.")
        else:
            print("The groups differ, but relaxed-schedule plans do NOT carry less risk.")
    else:
        print("No real difference in risk: the gap is noise, so the claim looks like folklore.")

    coin = "SAME"
    if "coin" in idx:
        ci = idx["coin"]
        h = [k for s, k, r in pairs if r[ci].strip().lower() == "heads"]
        t = [k for s, k, r in pairs if r[ci].strip().lower() == "tails"]
        coin, p2, d2 = verdict(h, t)
        print("Check, coin heads vs tails: p=%.4g, delta=%.3f -> %s" % (p2, d2, coin))
    return {"named": named, "coin": coin}


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    picks = None
    if len(sys.argv) > 2:
        picks = [int(x) for x in sys.argv[2:]]
    res = analyse(sys.argv[1], picks)
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
