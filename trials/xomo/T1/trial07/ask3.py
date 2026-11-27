import csv
import sys
import math
import statistics


def load(path, rows_sel=None):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    if rows_sel:
        rows = [rows[i] for i in rows_sel if 0 <= i < len(rows)]
    return header, rows


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def mwu(a, b):
    """Return two-sided p (normal approx, tie corrected) and Cliff's delta."""
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 1.0, 0.0
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    n = len(allv)
    ranks = [0.0] * n
    i = 0
    tie_term = 0.0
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
    if var <= 0:
        return 1.0, 0.0
    z = (u1 - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    delta = (2 * u1 / (n1 * n2)) - 1
    return p, delta


def verdict(a, b):
    p, d = mwu(a, b)
    diff = p < 0.05 and abs(d) >= 0.147
    return ("DIFFERENT" if diff else "SAME"), p, d


def main():
    path = sys.argv[1]
    sel = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, rows = load(path, sel)
    idx = {h: i for i, h in enumerate(header)}
    si, ri = idx["SCED"], idx["RISKS-"]

    data = []
    for r in rows:
        s, k = num(r[si]), num(r[ri])
        if s is not None and k is not None:
            data.append((s, k, r))
    med = statistics.median(s for s, _, _ in data)
    hi = [k for s, k, _ in data if s > med]
    lo = [k for s, k, _ in data if s <= med]
    named, p, d = verdict(hi, lo)

    print(f"SCED median: {med}")
    print(f"Relaxed (SCED > median): n={len(hi)}, median risk={statistics.median(hi) if hi else 'NA'}, "
          f"mean={statistics.mean(hi) if hi else float('nan'):.3f}")
    print(f"Others: n={len(lo)}, median risk={statistics.median(lo) if lo else 'NA'}, "
          f"mean={statistics.mean(lo) if lo else float('nan'):.3f}")
    print(f"Mann-Whitney p={p:.4g}, Cliff's delta={d:.3f}")
    if named == "DIFFERENT":
        direction = "lower" if statistics.mean(hi) < statistics.mean(lo) else "higher"
        print(f"The relaxed-schedule plans really differ: their risk is {direction}.")
    else:
        print("No real difference in risk between relaxed and other plans; the gap is noise (folklore).")

    coin = "SAME"
    if "coin" in idx:
        ci = idx["coin"]
        h = [k for _, k, r in data if r[ci].strip().lower() == "heads"]
        t = [k for _, k, r in data if r[ci].strip().lower() == "tails"]
        coin, cp, cd = verdict(h, t)
        print(f"Check (coin heads vs tails): p={cp:.4g}, delta={cd:.3f} -> {coin}")

    print("RESULT " + '{"named": "%s", "coin": "%s"}' % (named, coin))


if __name__ == "__main__":
    main()
