import csv
import json
import math
import sys


def load(path, rows_sel=None):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        data = [r for r in rd if r]
    if rows_sel is not None:
        data = [data[i] for i in rows_sel if 0 <= i < len(data)]
    return header, data


def col(header, data, name):
    i = header.index(name)
    return [r[i].strip() if i < len(r) else "?" for r in data]


def num(x):
    try:
        return float(x)
    except Exception:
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
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            rk[order[k]] = avg
        ties.append(j - i + 1)
        i = j + 1
    return rk, ties


def compare(a, b):
    """Mann-Whitney U (normal approx, tie corrected) + Cliff's delta."""
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 1.0, 0.0
    allv = a + b
    rk, ties = ranks(allv)
    r1 = sum(rk[:n1])
    u1 = r1 - n1 * (n1 + 1) / 2
    n = n1 + n2
    mu = n1 * n2 / 2
    tc = sum(t**3 - t for t in ties)
    var = n1 * n2 / 12 * ((n + 1) - tc / (n * (n - 1)))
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


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def main():
    path = sys.argv[1]
    sel = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, data = load(path, sel)
    risk = [num(x) for x in col(header, data, "RISKS-")]
    sced = [num(x) for x in col(header, data, "SCED")]

    med = median([s for s in sced if s is not None])
    hi, lo = [], []
    for s, r in zip(sced, risk):
        if s is None or r is None:
            continue
        (hi if s > med else lo).append(r)
    named, p, d = verdict(hi, lo)
    print(f"SCED median = {med}")
    print(f"Relaxed half (SCED > median): n={len(hi)}, mean risk={mean(hi):.3f}, median={median(hi) if hi else float('nan'):.3f}")
    print(f"Other rows: n={len(lo)}, mean risk={mean(lo):.3f}, median={median(lo) if lo else float('nan'):.3f}")
    print(f"Mann-Whitney p={p:.4g}, Cliff's delta={d:.3f}")
    if named == "DIFFERENT":
        direction = "lower" if mean(hi) < mean(lo) else "higher"
        print(f"The relaxed-schedule plans really do carry {direction} risk.")
    else:
        print("Any gap in risk between relaxed and other plans is noise; the folklore is not supported.")

    coin_res = "SAME"
    if "coin" in header:
        cn = col(header, data, "coin")
        h, t = [], []
        for c, r in zip(cn, risk):
            if r is None:
                continue
            c = c.lower()
            if c == "heads":
                h.append(r)
            elif c == "tails":
                t.append(r)
        coin_res, cp, cd = verdict(h, t)
        print(f"Check (coin heads vs tails): p={cp:.4g}, delta={cd:.3f} -> {coin_res}")

    print("RESULT " + json.dumps({"named": named, "coin": coin_res}))


if __name__ == "__main__":
    main()
