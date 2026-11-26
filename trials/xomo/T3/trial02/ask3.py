import sys
import csv
import json
import math


def load(path, only_rows=None):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    if only_rows:
        rows = [rows[i] for i in only_rows if 0 <= i < len(rows)]
    return header, rows


def val(row, idx):
    if idx >= len(row):
        return None
    v = row[idx].strip()
    if v == "?" or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    tie = 0.0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        t = j - i + 1
        tie += t ** 3 - t
        i = j + 1
    return r, tie


def compare(a, b):
    """Mann-Whitney U (normal approx, tie corrected) plus Cliff's delta."""
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 1.0, 0.0
    r, tie = ranks(a + b)
    r1 = sum(r[:n1])
    u1 = r1 - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    mu = n1 * n2 / 2.0
    var = n1 * n2 / 12.0 * ((n + 1) - tie / (n * (n - 1)))
    if var <= 0:
        return 1.0, 0.0
    z = (u1 - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    delta = (2 * u1 / (n1 * n2)) - 1
    return p, delta


def verdict(a, b):
    p, d = compare(a, b)
    diff = p < 0.05 and abs(d) >= 0.147
    return ("DIFFERENT" if diff else "SAME"), p, d


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    path = sys.argv[1]
    only = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, rows = load(path, only)
    ri = header.index("RISKS-")
    si = header.index("SCED")
    scv = [val(r, si) for r in rows]
    med = median([v for v in scv if v is not None])
    hi, lo = [], []
    for r, s in zip(rows, scv):
        y = val(r, ri)
        if s is None or y is None:
            continue
        (hi if s > med else lo).append(y)
    named, p, d = verdict(hi, lo)
    print(f"SCED median = {med}")
    print(f"Relaxed half (SCED above median): n={len(hi)}, mean RISKS-={mean(hi):.3f}, median={median(hi) if hi else float('nan'):.3f}")
    print(f"Other rows: n={len(lo)}, mean RISKS-={mean(lo):.3f}, median={median(lo) if lo else float('nan'):.3f}")
    print(f"Mann-Whitney p={p:.4g}, Cliff's delta={d:.3f}")
    if named == "DIFFERENT":
        direction = "lower" if mean(hi) < mean(lo) else "higher"
        print(f"Relaxed-schedule plans really differ: their risk is {direction}.")
    else:
        print("No real difference in risk: the folklore is not supported by this data.")

    coin = "SAME"
    if "coin" in header:
        ci = header.index("coin")
        h, t = [], []
        for r in rows:
            y = val(r, ri)
            if y is None or ci >= len(r):
                continue
            c = r[ci].strip().lower()
            if c == "heads":
                h.append(y)
            elif c == "tails":
                t.append(y)
        coin, cp, cd = verdict(h, t)
        print(f"Check, coin heads vs tails: p={cp:.4g}, delta={cd:.3f} -> {coin}")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
