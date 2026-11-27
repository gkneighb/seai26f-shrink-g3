import sys
import json
import math

import numpy as np

from ask1 import load, to_float


def avg_ranks(x):
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return ranks


def mann_whitney(a, b):
    """Two-sided p-value (normal approx, tie-corrected) and Cliff's delta."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 1.0, 0.0
    allv = np.concatenate([a, b])
    r = avg_ranks(allv)
    u1 = r[:n1].sum() - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    _, counts = np.unique(allv, return_counts=True)
    tie = (counts ** 3 - counts).sum()
    var = n1 * n2 / 12.0 * ((n + 1) - tie / (n * (n - 1)))
    delta = 2 * u1 / (n1 * n2) - 1
    if var <= 0:
        return 1.0, 0.0
    z = (u1 - n1 * n2 / 2.0) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    return p, delta


def verdict(a, b):
    p, delta = mann_whitney(a, b)
    different = p < 0.05 and abs(delta) >= 0.147
    return ("DIFFERENT" if different else "SAME"), p, delta


def risk_index(header):
    for i, h in enumerate(header):
        if h == "RISKS-":
            return i
    return None


def analyse(header, rows):
    ri = risk_index(header)
    si = header.index("SCED")
    out = {}
    sced = [to_float(r[si]) if si < len(r) else None for r in rows]
    risk = [to_float(r[ri]) if ri < len(r) else None for r in rows]
    vals = [s for s in sced if s is not None]
    med = float(np.median(vals))
    hi = [risk[n] for n in range(len(rows))
          if sced[n] is not None and risk[n] is not None and sced[n] > med]
    lo = [risk[n] for n in range(len(rows))
          if sced[n] is not None and risk[n] is not None and sced[n] <= med]
    out["named"] = (verdict(hi, lo), hi, lo, med)
    if "coin" in header:
        ci = header.index("coin")
        heads, tails = [], []
        for n, r in enumerate(rows):
            if risk[n] is None or ci >= len(r):
                continue
            c = r[ci].strip().lower()
            if c == "heads":
                heads.append(risk[n])
            elif c == "tails":
                tails.append(risk[n])
        out["coin"] = (verdict(heads, tails), heads, tails, None)
    else:
        out["coin"] = (("SAME", 1.0, 0.0), [], [], None)
    return out


def mean(x):
    return float(np.mean(x)) if len(x) else float("nan")


def main():
    path = sys.argv[1]
    header, rows = load(path)
    res = analyse(header, rows)
    (v, p, d), hi, lo, med = res["named"]
    print(f"RISKS- for plans with SCED above its median ({med:g}) vs the rest:")
    print(f"  relaxed half: n={len(hi)}, mean={mean(hi):.3f}, median={float(np.median(hi)) if hi else float('nan'):.3f}")
    print(f"  other rows:   n={len(lo)}, mean={mean(lo):.3f}, median={float(np.median(lo)) if lo else float('nan'):.3f}")
    print(f"  Mann-Whitney p={p:.4g}, Cliff's delta={d:.3f} -> {v}")
    if v == "DIFFERENT":
        print("  The relaxed plans carry " + ("less" if mean(hi) < mean(lo) else "more") + " risk: not folklore.")
    else:
        print("  No real difference in risk: the belief is not supported by this data.")
    (cv, cp, cd), h, t, _ = res["coin"]
    print(f"Check, coin heads (n={len(h)}, mean={mean(h):.3f}) vs tails (n={len(t)}, mean={mean(t):.3f}): "
          f"p={cp:.4g}, delta={cd:.3f} -> {cv}")
    print("RESULT " + json.dumps({"named": v, "coin": cv}))


if __name__ == "__main__":
    main()
