import sys
import json

import numpy as np

from ask1 import load

GOALS = ["Is_LM+", "Is_FE+"]


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def perm_test(a, b, n_perm=5000, seed=0):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 2 or len(b) < 2:
        return 1.0, 0.0
    obs = a.mean() - b.mean()
    allv = np.concatenate([a, b])
    na = len(a)
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        rng.shuffle(allv)
        d = allv[:na].mean() - allv[na:].mean()
        if abs(d) >= abs(obs) - 1e-12:
            count += 1
    return (count + 1) / (n_perm + 1), obs


def compare(header, rows, assign, label_a, label_b):
    idx = {h: i for i, h in enumerate(header)}
    goals = [g for g in GOALS if g in idx]
    groups = {0: [], 1: []}
    for r in rows:
        k = assign(r, idx)
        if k is None:
            continue
        groups[k].append(r)
    alpha = 0.05 / max(1, len(goals))
    different = False
    print(f"{label_a}: n={len(groups[1])}; {label_b}: n={len(groups[0])}")
    for g in goals:
        vals = {}
        for k in (0, 1):
            v = []
            for r in groups[k]:
                if idx[g] < len(r):
                    x = num(r[idx[g]])
                    if x is not None:
                        v.append(1.0 if x > 0 else 0.0)
            vals[k] = v
        p, d = perm_test(vals[1], vals[0])
        ma = float(np.mean(vals[1])) if vals[1] else float("nan")
        mb = float(np.mean(vals[0])) if vals[0] else float("nan")
        print(f"  {g}: rate {label_a}={ma:.3f}, {label_b}={mb:.3f}, "
              f"diff={d:+.3f}, p={p:.4f}")
        if p < alpha:
            different = True
    return "DIFFERENT" if different else "SAME"


def named_assign(r, idx):
    if "LOC_method" not in idx or idx["LOC_method"] >= len(r):
        return None
    x = num(r[idx["LOC_method"]])
    if x is None:
        return None
    return 1 if x > 50 else 0


def coin_assign(r, idx):
    if "coin" not in idx or idx["coin"] >= len(r):
        return None
    v = r[idx["coin"]].strip().lower()
    if v == "heads":
        return 1
    if v == "tails":
        return 0
    return None


def main():
    path = sys.argv[1]
    header, rows = load(path)
    print("Is LOC_method > 50 associated with smelliness?")
    named = compare(header, rows, named_assign, "LOC>50", "LOC<=50")
    if "coin" in header:
        print("Check: coin heads vs tails")
        coin = compare(header, rows, coin_assign, "heads", "tails")
    else:
        coin = "SAME"
    if named == "DIFFERENT":
        print("The data supports the senior dev: methods over 50 lines differ in smell rates.")
    else:
        print("No reliable difference found for the 50-line threshold.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
