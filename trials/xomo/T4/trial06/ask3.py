import sys
import json
import math

import numpy as np

from ask1 import load, to_num


def mann_whitney(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 1.0, 0.0
    allv = np.concatenate([a, b])
    order = np.argsort(allv, kind="mergesort")
    sorted_v = allv[order]
    ranks = np.empty(len(allv))
    i = 0
    tie_term = 0.0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        r = (i + j) / 2.0 + 1
        ranks[order[i:j + 1]] = r
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    r1 = ranks[:n1].sum()
    u1 = r1 - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    mu = n1 * n2 / 2.0
    var = n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1))) if n > 1 else 0.0
    delta = 2 * u1 / (n1 * n2) - 1
    if var <= 0:
        return 1.0, delta
    z = (abs(u1 - mu) - 0.5) / math.sqrt(var)
    z = max(z, 0.0)
    p = math.erfc(z / math.sqrt(2))
    return p, delta


def verdict(a, b):
    if len(a) < 2 or len(b) < 2:
        return "SAME", 1.0, 0.0
    p, d = mann_whitney(a, b)
    diff = p < 0.05 and abs(d) >= 0.147
    return ("DIFFERENT" if diff else "SAME"), p, d


def analyse(path):
    header, rows = load(path)
    idx = {h: i for i, h in enumerate(header)}
    ri = idx["RISKS-"]
    si = idx["SCED"]
    ci = idx.get("coin")

    def get(r, i):
        return to_num(r[i]) if i < len(r) else None

    sced = [get(r, si) for r in rows]
    known = [v for v in sced if v is not None]
    med = float(np.median(known))
    hi, lo = [], []
    for r, s in zip(rows, sced):
        k = get(r, ri)
        if k is None or s is None:
            continue
        (hi if s > med else lo).append(k)
    named = verdict(hi, lo)

    coin = ("SAME", 1.0, 0.0)
    heads, tails = [], []
    if ci is not None:
        for r in rows:
            k = get(r, ri)
            if k is None or ci >= len(r):
                continue
            c = r[ci].strip().lower()
            if c == "heads":
                heads.append(k)
            elif c == "tails":
                tails.append(k)
        coin = verdict(heads, tails)
    return med, hi, lo, named, heads, tails, coin


def main():
    path = sys.argv[1]
    med, hi, lo, named, heads, tails, coin = analyse(path)
    print(f"SCED median = {med:g}")
    if hi and lo:
        print(f"Relaxed half (SCED > median): n={len(hi)}, mean risk={np.mean(hi):.3f}, median={np.median(hi):.3f}")
        print(f"Other plans: n={len(lo)}, mean risk={np.mean(lo):.3f}, median={np.median(lo):.3f}")
    print(f"Mann-Whitney p={named[1]:.4f}, Cliff's delta={named[2]:.3f} -> {named[0]}")
    if named[0] == "DIFFERENT":
        direction = "less" if np.mean(hi) < np.mean(lo) else "more"
        print(f"Relaxed-schedule plans really carry {direction} risk.")
    else:
        print("No reliable difference in risk: the relaxed-schedule claim looks like folklore.")
    if heads or tails:
        print(f"Check (coin heads vs tails): p={coin[1]:.4f}, delta={coin[2]:.3f} -> {coin[0]}")
    print("RESULT " + json.dumps({"named": named[0], "coin": coin[0]}))


if __name__ == "__main__":
    main()
