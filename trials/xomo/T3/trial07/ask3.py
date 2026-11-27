import sys
import csv
import json
import math


def load(path, rows=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = [h.strip() for h in next(r)]
        data = [row for row in r if row]
    if rows:
        data = [data[i] for i in rows if 0 <= i < len(data)]
    return header, data


def to_num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def median(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return float("nan")
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def rank_test(a, b):
    """Mann-Whitney U (normal approx, tie-corrected) and Cliff's delta."""
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 1.0, 0.0
    allv = sorted([(x, 0) for x in a] + [(x, 1) for x in b])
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
    var = n1 * n2 / 12 * ((n + 1) - tie_term / (n * (n - 1)))
    if var <= 0:
        return 1.0, 0.0
    z = (u1 - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    delta = (2 * u1 / (n1 * n2)) - 1
    return p, delta


def verdict(a, b):
    p, d = rank_test(a, b)
    diff = p < 0.05 and abs(d) >= 0.147
    return ("DIFFERENT" if diff else "SAME"), p, d


def main():
    path = sys.argv[1]
    rows = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, data = load(path, rows)
    idx = {h: i for i, h in enumerate(header)}
    ri = idx["RISKS-"]
    si = idx["SCED"]

    recs = []
    for row in data:
        if len(row) < len(header):
            continue
        risk = to_num(row[ri])
        sced = to_num(row[si])
        if risk is None:
            continue
        recs.append((row, risk, sced))

    sc = [s for _, _, s in recs if s is not None]
    med = median(sc)
    hi = [r for _, r, s in recs if s is not None and s > med]
    lo = [r for _, r, s in recs if s is not None and s <= med]
    named, p, d = verdict(hi, lo)

    print("Question: do plans with a more relaxed schedule (SCED above median %.3g) carry less risk?" % med)
    print("Relaxed group: n=%d, median RISKS- = %.3f, mean = %.3f" % (
        len(hi), median(hi), sum(hi) / max(1, len(hi))))
    print("Other rows:    n=%d, median RISKS- = %.3f, mean = %.3f" % (
        len(lo), median(lo), sum(lo) / max(1, len(lo))))
    print("Mann-Whitney p = %.4g, Cliff's delta = %.3f" % (p, d))
    if named == "DIFFERENT":
        direction = "lower" if median(hi) < median(lo) or (d < 0) else "higher"
        print("Relaxed-schedule plans really differ in risk (they tend to be %s risk)." % direction)
    else:
        print("No real difference in risk: the gap is within noise, so 'always safer' looks like folklore.")

    coin_res = "SAME"
    if "coin" in idx:
        ci = idx["coin"]
        h = [r for row, r, _ in recs if row[ci].strip().lower() == "heads"]
        t = [r for row, r, _ in recs if row[ci].strip().lower() == "tails"]
        coin_res, cp, cd = verdict(h, t)
        print("Check (coin heads vs tails): p = %.4g, delta = %.3f -> %s" % (cp, cd, coin_res))

    print("RESULT " + json.dumps({"named": named, "coin": coin_res}))


if __name__ == "__main__":
    main()
