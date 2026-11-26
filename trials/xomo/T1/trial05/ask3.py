import csv
import sys
import json
import math


def load(path, rows_sel=None):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    if rows_sel is not None:
        rows = [rows[i] for i in rows_sel if 0 <= i < len(rows)]
    return header, rows


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def mann_whitney(a, b):
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 1.0, 0.0
    allv = sorted([(x, 0) for x in a] + [(x, 1) for x in b])
    ranks = [0.0] * len(allv)
    i = 0
    tie = 0.0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = r
        t = j - i + 1
        tie += t ** 3 - t
        i = j + 1
    r1 = sum(r for r, (_, g) in zip(ranks, allv) if g == 0)
    u1 = r1 - n1 * (n1 + 1) / 2
    n = n1 + n2
    mu = n1 * n2 / 2
    var = n1 * n2 / 12 * ((n + 1) - tie / (n * (n - 1))) if n > 1 else 0
    delta = 2 * u1 / (n1 * n2) - 1
    if var <= 0:
        return 1.0, delta
    z = (u1 - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    return p, delta


def verdict(a, b):
    p, d = mann_whitney(a, b)
    diff = p < 0.05 and abs(d) >= 0.147
    return ("DIFFERENT" if diff else "SAME"), p, d


def main():
    path = sys.argv[1]
    sel = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, rows = load(path, sel)
    idx = {h: i for i, h in enumerate(header)}
    si, ri = idx["SCED"], idx["RISKS-"]
    pairs = []
    for r in rows:
        if len(r) < len(header):
            continue
        s, k = num(r[si]), num(r[ri])
        if s is None or k is None:
            continue
        pairs.append((s, k, r))
    med = median([p[0] for p in pairs])
    hi = [p[1] for p in pairs if p[0] > med]
    lo = [p[1] for p in pairs if p[0] <= med]
    named, p, d = verdict(hi, lo)
    print(f"SCED median = {med}")
    print(f"Relaxed (SCED > median): n={len(hi)}, median RISKS-={median(hi) if hi else 'NA'}")
    print(f"Others: n={len(lo)}, median RISKS-={median(lo) if lo else 'NA'}")
    print(f"Mann-Whitney p={p:.4g}, Cliff's delta={d:.3f}")
    if named == "DIFFERENT":
        print("Relaxed-schedule plans really differ in risk" +
              (" (lower)." if d < 0 else " (higher)."))
    else:
        print("No real difference in risk: the gap is noise.")

    coin = "SAME"
    if "coin" in idx:
        ci = idx["coin"]
        h, t = [], []
        for r in rows:
            if len(r) < len(header):
                continue
            k = num(r[ri])
            if k is None:
                continue
            c = r[ci].strip().lower()
            if c == "heads":
                h.append(k)
            elif c == "tails":
                t.append(k)
        coin, p2, d2 = verdict(h, t)
        print(f"Coin check: p={p2:.4g}, delta={d2:.3f} -> {coin}")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
