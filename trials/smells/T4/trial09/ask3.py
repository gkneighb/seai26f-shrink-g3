import sys
import json

from ask1 import load, num


def group_test(a, b, n_perm=5000, seed=0):
    """Permutation test on the difference of means. Returns (mean_a, mean_b, p)."""
    import numpy as np
    if len(a) == 0 or len(b) == 0:
        return None, None, 1.0
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    obs = abs(a.mean() - b.mean())
    allv = np.concatenate([a, b])
    na = len(a)
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(allv)
        d = abs(perm[:na].mean() - perm[na:].mean())
        if d >= obs - 1e-12:
            count += 1
    p = (count + 1) / (n_perm + 1)
    return float(a.mean()), float(b.mean()), p


def compare(header, rows, assign, label, alpha=0.05):
    goals = [h for h in header if h.endswith("+")]
    gidx = [header.index(g) for g in goals]
    groups = [assign(r) for r in rows]
    corrected = alpha / max(1, len(goals))
    different = False
    print(f"== {label} ==")
    n1 = sum(1 for g in groups if g == 1)
    n0 = sum(1 for g in groups if g == 0)
    print(f"group sizes: first={n1}, second={n0}")
    for g, gi in zip(goals, gidx):
        a, b = [], []
        for r, grp in zip(rows, groups):
            if grp is None or gi >= len(r) or r[gi] == "?":
                continue
            v = num(r[gi])
            if v is None:
                continue
            (a if grp == 1 else b).append(v)
        ma, mb, p = group_test(a, b)
        if ma is None:
            print(f"{g}: not enough data")
            continue
        print(f"{g}: first mean={ma:.3f} (n={len(a)}), second mean={mb:.3f} "
              f"(n={len(b)}), p={p:.4f}")
        if p < corrected:
            different = True
    verdict = "DIFFERENT" if different else "SAME"
    print(f"{label}: {verdict}")
    return verdict


def main():
    header, rows = load(sys.argv[1])
    li = header.index("LOC_method")

    def by_loc(r):
        v = num(r[li]) if li < len(r) and r[li] != "?" else None
        if v is None:
            return None
        return 1 if v > 50 else 0

    named = compare(header, rows, by_loc, "LOC_method > 50 vs others")

    coin = "SAME"
    if "coin" in header:
        ci = header.index("coin")

        def by_coin(r):
            if ci >= len(r):
                return None
            v = r[ci].strip().lower()
            if v == "heads":
                return 1
            if v == "tails":
                return 0
            return None

        coin = compare(header, rows, by_coin, "coin heads vs tails")

    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
