import sys
import json

import numpy as np
from scipy.stats import rankdata

from ask1 import load, to_float


def compare(a, b, perms=5000, seed=0):
    """Rank-based permutation test plus Cliff's delta effect size."""
    a = np.array(a, float)
    b = np.array(b, float)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 1.0, 0.0, "SAME"
    allv = np.concatenate([a, b])
    r = rankdata(allv)
    obs = r[:n1].mean() - r[n1:].mean()
    rng = np.random.default_rng(seed)
    cnt = 0
    done = 0
    chunk = 500
    while done < perms:
        k = min(chunk, perms - done)
        idx = np.argsort(rng.random((k, n1 + n2)), axis=1)[:, :n1]
        s = r[idx].sum(axis=1)
        d = s / n1 - (r.sum() - s) / n2
        cnt += int(np.sum(np.abs(d) >= abs(obs) - 1e-12))
        done += k
    p = (cnt + 1) / (perms + 1)
    u = r[:n1].sum() - n1 * (n1 + 1) / 2
    delta = 2 * u / (n1 * n2) - 1
    verdict = "DIFFERENT" if (p < 0.05 and abs(delta) >= 0.147) else "SAME"
    return p, delta, verdict


def column(header, name):
    for i, h in enumerate(header):
        if h == name:
            return i
    return None


def main():
    path = sys.argv[1]
    header, rows = load(path)
    ri = column(header, "RISKS-")
    si = column(header, "SCED")
    ci = column(header, "coin")

    def get(r, i):
        return r[i].strip() if i is not None and i < len(r) else "?"

    risk = [to_float(get(r, ri)) for r in rows]
    sced = [to_float(get(r, si)) for r in rows]
    known = [s for s in sced if s is not None]
    med = float(np.median(known)) if known else 0.0

    hi, lo = [], []
    for k in range(len(rows)):
        if risk[k] is None or sced[k] is None:
            continue
        (hi if sced[k] > med else lo).append(risk[k])
    p1, d1, v1 = compare(hi, lo)

    print(f"SCED median = {med:g}")
    if hi and lo:
        print(f"Relaxed half (SCED > median): n={len(hi)}, mean RISKS-={np.mean(hi):.3f}, "
              f"median={np.median(hi):.3f}")
        print(f"Other rows: n={len(lo)}, mean RISKS-={np.mean(lo):.3f}, "
              f"median={np.median(lo):.3f}")
    print(f"Permutation p={p1:.4f}, Cliff's delta={d1:.3f} -> {v1}")
    if v1 == "DIFFERENT":
        direction = "less" if np.mean(hi) < np.mean(lo) else "more"
        print(f"Relaxed-schedule plans carry {direction} risk: a real difference.")
    else:
        print("No real difference in risk: the relaxed-schedule claim looks like folklore.")

    v2 = "SAME"
    if ci is not None:
        heads, tails = [], []
        for k, r in enumerate(rows):
            if risk[k] is None:
                continue
            c = get(r, ci).lower()
            if c == "heads":
                heads.append(risk[k])
            elif c == "tails":
                tails.append(risk[k])
        p2, d2, v2 = compare(heads, tails)
        print(f"Check (coin heads vs tails): p={p2:.4f}, Cliff's delta={d2:.3f} -> {v2}")
    print("RESULT " + json.dumps({"named": v1, "coin": v2}))


if __name__ == "__main__":
    main()
