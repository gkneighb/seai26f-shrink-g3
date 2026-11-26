import csv
import json
import math
import sys


def load(path, rows_sel=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = [h.strip() for h in next(r)]
        rows = [x for x in r if x]
    if rows_sel is not None:
        rows = [rows[i] for i in rows_sel if 0 <= i < len(rows)]
    return header, rows


def num(v):
    v = v.strip()
    if v == "?" or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def mwu(a, b):
    """Two-sided Mann-Whitney p-value (normal approx, tie-corrected) and Cliff's delta."""
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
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
    r1 = sum(rk for rk, (v, g) in zip(ranks, allv) if g == 0)
    u1 = r1 - n1 * (n1 + 1) / 2
    mu = n1 * n2 / 2
    var = n1 * n2 / 12 * ((n + 1) - tie_term / (n * (n - 1)))
    delta = 2 * u1 / (n1 * n2) - 1
    if var <= 0:
        return 1.0, 0.0
    z = (u1 - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    return p, delta


def verdict(a, b):
    p, d = mwu(a, b)
    diff = p < 0.05 and abs(d) >= 0.147
    return ("DIFFERENT" if diff else "SAME"), p, d


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def main():
    path = sys.argv[1]
    sel = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, rows = load(path, sel)
    idx = {h: i for i, h in enumerate(header)}
    ri, si = idx["RISKS-"], idx["SCED"]

    sced = [num(r[si]) for r in rows if len(r) > si]
    med = median([s for s in sced if s is not None])
    hi, lo = [], []
    for r in rows:
        s, k = num(r[si]), num(r[ri])
        if s is None or k is None:
            continue
        (hi if s > med else lo).append(k)
    named, p, d = verdict(hi, lo)
    print(f"SCED median = {med}")
    print(f"Risk, SCED above median: n={len(hi)}, mean={mean(hi):.3f}, median={median(hi) if hi else float('nan'):.3f}")
    print(f"Risk, other rows:        n={len(lo)}, mean={mean(lo):.3f}, median={median(lo) if lo else float('nan'):.3f}")
    print(f"Mann-Whitney p={p:.4g}, Cliff's delta={d:.3f}")
    if named == "DIFFERENT":
        direction = "lower" if mean(hi) < mean(lo) else "higher"
        print(f"The relaxed-schedule plans really differ: their risk is {direction}.")
    else:
        print("No real difference in risk between relaxed and other plans; any gap is noise.")

    coin = "SAME"
    if "coin" in idx:
        ci = idx["coin"]
        h, t = [], []
        for r in rows:
            k = num(r[ri])
            if k is None or len(r) <= ci:
                continue
            c = r[ci].strip().lower()
            if c == "heads":
                h.append(k)
            elif c == "tails":
                t.append(k)
        coin, cp, cd = verdict(h, t)
        print(f"Coin check: p={cp:.4g}, Cliff's delta={cd:.3f} -> {coin}")

    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
