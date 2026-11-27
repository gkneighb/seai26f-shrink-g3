import sys
import json

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL


def compare(a, b, n_perm=5000, seed=0):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 2 or len(b) < 2:
        return "SAME", 1.0
    rng = np.random.default_rng(seed)
    # Welch-style statistic with permutation test on rank-free values
    def stat(x, y):
        return abs(np.mean(x) - np.mean(y)) / np.sqrt(
            np.var(x, ddof=1) / len(x) + np.var(y, ddof=1) / len(y) + 1e-300)
    obs = stat(a, b)
    allv = np.concatenate([a, b])
    na = len(a)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(allv)
        if stat(p[:na], p[na:]) >= obs:
            cnt += 1
    pval = (cnt + 1) / (n_perm + 1)
    # also a rank-based check (Mann-Whitney) to be robust to skew
    try:
        from scipy.stats import mannwhitneyu
        pm = mannwhitneyu(a, b, alternative="two-sided").pvalue
        pval = max(pval, pm) if False else min(max(pval, pm), 1.0)
    except Exception:
        pass
    return ("DIFFERENT" if pval < 0.01 else "SAME"), pval


def describe(name, a, b, la, lb, verdict, p):
    print(f"{name}: {la} n={len(a)} median {np.median(a):.4g} mean {np.mean(a):.4g}; "
          f"{lb} n={len(b)} median {np.median(b):.4g} mean {np.mean(b):.4g}; "
          f"p={p:.3g} -> {verdict}")


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gi = header.index(GOAL)
    bi = header.index("batch_size") if "batch_size" in header else None
    ci = header.index("coin") if "coin" in header else None

    named_a, named_b, coin_a, coin_b = [], [], [], []
    for r in rows:
        if len(r) <= gi:
            continue
        y = to_float(r[gi])
        if y is None:
            continue
        if bi is not None and bi < len(r):
            bv = to_float(r[bi])
            if bv is not None:
                (named_a if bv == 1 else named_b).append(y)
        if ci is not None and ci < len(r):
            c = r[ci].strip().lower()
            if c == "heads":
                coin_a.append(y)
            elif c == "tails":
                coin_b.append(y)

    named, pn = compare(named_a, named_b)
    if named_a and named_b:
        describe("batch_size", named_a, named_b, "batch=1", "others", named, pn)
    else:
        print("batch_size: not enough data in both groups")
    coin, pc = compare(coin_a, coin_b)
    if coin_a and coin_b:
        describe("coin", coin_a, coin_b, "heads", "tails", coin, pc)
    else:
        print("coin: column missing or not enough data")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
