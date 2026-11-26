import sys
import csv
import json
import math


def load(path, rows_sel=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = [h.strip() for h in next(r)]
        rows = [[c.strip() for c in row] for row in r if row]
    if rows_sel is not None:
        rows = [rows[i] for i in rows_sel if 0 <= i < len(rows)]
    return header, rows


def num(s):
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def median(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return float("nan")
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def mann_whitney(a, b):
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 1.0, 0.0
    allv = sorted([(x, 0) for x in a] + [(x, 1) for x in b])
    N = len(allv)
    ranks = [0.0] * N
    ties = 0.0
    i = 0
    while i < N:
        j = i
        while j + 1 < N and allv[j + 1][0] == allv[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        t = j - i + 1
        ties += t ** 3 - t
        i = j + 1
    r1 = sum(ranks[k] for k in range(N) if allv[k][1] == 0)
    u1 = r1 - n1 * (n1 + 1) / 2
    mu = n1 * n2 / 2
    var = n1 * n2 / 12 * ((N + 1) - ties / (N * (N - 1))) if N > 1 else 0
    if var <= 0:
        return 1.0, 0.0
    z = (u1 - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    delta = 2 * u1 / (n1 * n2) - 1
    return p, delta


def judge(a, b):
    p, d = mann_whitney(a, b)
    diff = p < 0.05 and abs(d) >= 0.147
    return ("DIFFERENT" if diff else "SAME"), p, d


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def main():
    path = sys.argv[1]
    sel = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, rows = load(path, sel)
    idx = {h: i for i, h in enumerate(header)}
    ri, si = idx["RISKS-"], idx["SCED"]
    data = []
    for row in rows:
        if len(row) < len(header):
            continue
        data.append(row)
    sced_vals = [num(r[si]) for r in data if num(r[si]) is not None]
    med = median(sced_vals)
    hi, lo = [], []
    for r in data:
        s, k = num(r[si]), num(r[ri])
        if s is None or k is None:
            continue
        (hi if s > med else lo).append(k)
    named, p, d = judge(hi, lo)
    print(f"SCED median = {med}")
    print(f"Relaxed half (SCED > median): n={len(hi)}, mean risk={mean(hi):.3f}, median={median(hi):.3f}")
    print(f"Other rows: n={len(lo)}, mean risk={mean(lo):.3f}, median={median(lo):.3f}")
    print(f"Mann-Whitney p={p:.4g}, Cliff's delta={d:.3f}")
    if named == "DIFFERENT":
        direction = "lower" if mean(hi) < mean(lo) else "higher"
        print(f"The groups really differ: relaxed-schedule plans carry {direction} risk.")
    else:
        print("No meaningful difference in risk: the 'relaxed is safer' claim looks like folklore here.")

    coin = "SAME"
    if "coin" in idx:
        ci = idx["coin"]
        h, t = [], []
        for r in data:
            k = num(r[ri])
            if k is None:
                continue
            c = r[ci].lower()
            if c == "heads":
                h.append(k)
            elif c == "tails":
                t.append(k)
        coin, pc, dc = judge(h, t)
        print(f"Coin check: heads n={len(h)}, tails n={len(t)}, p={pc:.4g}, delta={dc:.3f} -> {coin}")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
