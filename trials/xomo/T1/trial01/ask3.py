import csv
import sys
import json
import math


def load(path, only=None):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = rows[1:]
    if only:
        data = [data[i] for i in only if 0 <= i < len(data)]
    return header, data


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def compare(a, b):
    """Mann-Whitney (tie-corrected normal approx) plus Cliff's delta."""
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
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = r
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    r1 = sum(r for r, (v, g) in zip(ranks, allv) if g == 0)
    u1 = r1 - n1 * (n1 + 1) / 2
    mu = n1 * n2 / 2
    var = n1 * n2 / 12 * ((n + 1) - tie_term / (n * (n - 1)))
    delta = (2 * u1 / (n1 * n2)) - 1
    if var <= 0:
        return 1.0, 0.0
    z = (u1 - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    return p, delta


def verdict(p, delta):
    return "DIFFERENT" if (p < 0.05 and abs(delta) >= 0.147) else "SAME"


def main():
    path = sys.argv[1]
    only = [int(x) for x in sys.argv[2:] if x.lstrip("-").isdigit()]
    header, data = load(path, only or None)
    idx = {h: i for i, h in enumerate(header)}
    ri = idx["RISKS-"]
    si = idx["SCED"]

    sced = [num(r[si]) for r in data if len(r) > si]
    sced_vals = [v for v in sced if v is not None]
    med = median(sced_vals)

    hi, lo = [], []
    for r in data:
        if len(r) <= max(ri, si):
            continue
        s, k = num(r[si]), num(r[ri])
        if s is None or k is None:
            continue
        (hi if s > med else lo).append(k)

    p, d = compare(hi, lo)
    named = verdict(p, d)

    coin = "SAME"
    if "coin" in idx:
        ci = idx["coin"]
        h, t = [], []
        for r in data:
            if len(r) <= max(ri, ci):
                continue
            k = num(r[ri])
            if k is None:
                continue
            c = r[ci].strip().lower()
            if c == "heads":
                h.append(k)
            elif c == "tails":
                t.append(k)
        pc, dc = compare(h, t)
        coin = verdict(pc, dc)

    mh = sum(hi) / len(hi) if hi else float("nan")
    ml = sum(lo) / len(lo) if lo else float("nan")
    print(f"SCED median = {med}")
    print(f"Relaxed half (SCED > median): n={len(hi)}, mean RISKS-={mh:.3f}, median={median(hi) if hi else float('nan'):.3f}")
    print(f"Other rows: n={len(lo)}, mean RISKS-={ml:.3f}, median={median(lo) if lo else float('nan'):.3f}")
    print(f"Mann-Whitney p={p:.4g}, Cliff's delta={d:.3f}")
    if named == "DIFFERENT":
        if mh < ml:
            print("Relaxed-schedule plans do carry less risk.")
        else:
            print("The groups differ, but relaxed-schedule plans do not carry less risk.")
    else:
        print("No real difference in risk: the relaxed-schedule belief looks like folklore.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
