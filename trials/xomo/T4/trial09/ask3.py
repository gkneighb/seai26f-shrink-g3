import sys
import json
import numpy as np
from ask1 import load
from ask2 import to_float, is_missing


def compare(a, b):
    a = np.array(a, float)
    b = np.array(b, float)
    if len(a) < 3 or len(b) < 3:
        return "SAME", float("nan"), 0.0
    from scipy.stats import mannwhitneyu
    try:
        p = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except ValueError:
        p = 1.0
    # Cliff's delta effect size
    gt = sum(int((a > x).sum()) for x in b)
    lt = sum(int((a < x).sum()) for x in b)
    delta = (gt - lt) / (len(a) * len(b))
    verdict = "DIFFERENT" if (p < 0.05 and abs(delta) >= 0.147) else "SAME"
    return verdict, p, delta


def analyze(path):
    header, rows = load(path)
    ri = header.index("RISKS-")
    si = header.index("SCED")

    def get(r, i):
        return r[i] if i < len(r) else "?"

    sced = [to_float(get(r, si)) if not is_missing(get(r, si)) else None for r in rows]
    known = [v for v in sced if v is not None]
    med = float(np.median(known))
    risk = [to_float(get(r, ri)) if not is_missing(get(r, ri)) else None for r in rows]

    hi, lo = [], []
    for s, k in zip(sced, risk):
        if s is None or k is None:
            continue
        (hi if s > med else lo).append(k)
    named, p1, d1 = compare(hi, lo)

    print(f"SCED median = {med}")
    print(f"Relaxed (SCED > median): n={len(hi)}, mean RISKS-={np.mean(hi) if hi else float('nan'):.3f}")
    print(f"Others: n={len(lo)}, mean RISKS-={np.mean(lo) if lo else float('nan'):.3f}")
    print(f"Mann-Whitney p={p1:.4g}, Cliff's delta={d1:.3f} -> {named}")

    coin = "SAME"
    if "coin" in header:
        ci = header.index("coin")
        h, t = [], []
        for r, k in zip(rows, risk):
            if k is None:
                continue
            c = get(r, ci).strip().lower()
            if c == "heads":
                h.append(k)
            elif c == "tails":
                t.append(k)
        coin, p2, d2 = compare(h, t)
        print(f"Coin check: heads n={len(h)}, tails n={len(t)}, p={p2:.4g}, delta={d2:.3f} -> {coin}")

    if named == "DIFFERENT":
        better = "lower" if np.mean(hi) < np.mean(lo) else "higher"
        print(f"Relaxed-schedule plans really differ, with {better} risk.")
    else:
        print("No real difference in risk: the relaxed-schedule idea looks like folklore.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    analyze(sys.argv[1])
