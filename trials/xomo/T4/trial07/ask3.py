import json
import math
import sys

import numpy as np

from ask1 import load, to_float


def ranks(a):
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    s = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and s[j + 1] == s[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return r, s


def compare(x, y):
    """Mann-Whitney U (tie-corrected normal approx) and Cliff's delta."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2:
        return 1.0, 0.0
    allv = np.concatenate([x, y])
    r, s = ranks(allv)
    u1 = r[:n1].sum() - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    _, counts = np.unique(allv, return_counts=True)
    tie = (counts ** 3 - counts).sum()
    var = n1 * n2 / 12.0 * ((n + 1) - tie / (n * (n - 1)))
    delta = 2 * u1 / (n1 * n2) - 1
    if var <= 0:
        return 1.0, delta
    z = (u1 - n1 * n2 / 2.0) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    return p, delta


def verdict(a, b):
    p, d = compare(a, b)
    diff = p < 0.05 and abs(d) >= 0.147
    return ("DIFFERENT" if diff else "SAME"), p, d


def risk_index(header):
    for i, h in enumerate(header):
        if h == "RISKS-":
            return i
    return None


def main():
    header, data = load(sys.argv[1])
    ri = risk_index(header)
    si = header.index("SCED")
    ci = header.index("coin") if "coin" in header else None

    def get(r, i):
        return r[i].strip() if i < len(r) else "?"

    sced = {}
    risk = {}
    for n, r in enumerate(data):
        s = to_float(get(r, si))
        k = to_float(get(r, ri))
        if s is not None and k is not None:
            sced[n] = s
            risk[n] = k
    med = float(np.median(list(sced.values())))
    hi = [risk[n] for n in sced if sced[n] > med]
    lo = [risk[n] for n in sced if sced[n] <= med]
    named, p1, d1 = verdict(hi, lo)
    print(f"SCED median = {med:g}")
    print(f"RISKS- for relaxed (SCED > median): n={len(hi)}, mean={np.mean(hi):.3f}, median={np.median(hi):.3f}")
    print(f"RISKS- for others: n={len(lo)}, mean={np.mean(lo):.3f}, median={np.median(lo):.3f}")
    print(f"Mann-Whitney p={p1:.4g}, Cliff's delta={d1:.3f} -> {named}")
    if named == "DIFFERENT":
        print("Relaxed-schedule plans carry " + ("higher" if np.mean(hi) > np.mean(lo) else "lower")
              + " risk; this is not folklore." if np.mean(hi) < np.mean(lo)
              else "Relaxed-schedule plans really differ, and they carry higher risk, contrary to the claim.")
    else:
        print("No reliable difference in risk: the 'relaxed is safer' claim looks like folklore.")

    coin = "SAME"
    if ci is not None:
        h = [risk[n] for n in risk if get(data[n], ci).lower() == "heads"]
        t = [risk[n] for n in risk if get(data[n], ci).lower() == "tails"]
        coin, p2, d2 = verdict(h, t)
        print(f"Check coin heads (n={len(h)}) vs tails (n={len(t)}): p={p2:.4g}, delta={d2:.3f} -> {coin}")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
