import json
import math
import sys

from ask1 import load, to_float


def ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    r = [0.0] * len(vals)
    ties = []
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        ties.append(j - i + 1)
        i = j + 1
    return r, ties


def compare(a, b):
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 1.0, 0.0
    r, ties = ranks(a + b)
    r1 = sum(r[:n1])
    u1 = r1 - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    mu = n1 * n2 / 2.0
    tie_term = sum(t ** 3 - t for t in ties)
    var = n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1)))
    if var <= 0:
        return 1.0, 0.0
    z = (u1 - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    delta = 2 * u1 / (n1 * n2) - 1
    return p, delta


def verdict(a, b):
    p, d = compare(a, b)
    return ("DIFFERENT" if p < 0.05 and abs(d) >= 0.147 else "SAME"), p, d


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def get(r, c):
    if c is None or c >= len(r) or r[c] == "?":
        return None
    return to_float(r[c])


def analyse(path):
    header, data = load(path)
    ri = header.index("RISKS-")
    si = header.index("SCED")
    ci = header.index("coin") if "coin" in header else None

    sced = [get(r, si) for r in data]
    known = [s for s in sced if s is not None]
    med = median(known)
    hi, lo = [], []
    for r, s in zip(data, sced):
        x = get(r, ri)
        if x is None or s is None:
            continue
        (hi if s > med else lo).append(x)
    named, p1, d1 = verdict(hi, lo)

    heads, tails = [], []
    if ci is not None:
        for r in data:
            x = get(r, ri)
            if x is None or ci >= len(r):
                continue
            v = r[ci].lower()
            if v == "heads":
                heads.append(x)
            elif v == "tails":
                tails.append(x)
    coin, p2, d2 = verdict(heads, tails) if ci is not None else ("SAME", 1.0, 0.0)

    print(f"SCED median = {med}")
    print(f"Relaxed half (SCED > median): n={len(hi)}, median RISKS-={median(hi) if hi else float('nan'):.3f}")
    print(f"Other rows: n={len(lo)}, median RISKS-={median(lo) if lo else float('nan'):.3f}")
    print(f"Mann-Whitney p={p1:.4f}, Cliff's delta={d1:.3f} -> {named}")
    print(f"Check coin heads vs tails: p={p2:.4f}, delta={d2:.3f} -> {coin}")
    if named == "DIFFERENT":
        if median(hi) < median(lo):
            print("Relaxed schedules really do carry less risk.")
        else:
            print("Relaxed schedules really differ, but they do not carry less risk.")
    else:
        print("No real difference in risk: the 'always safer' claim looks like folklore.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


def main():
    analyse(sys.argv[1])


if __name__ == "__main__":
    main()
