import sys
import json

from ask1 import load, num

import numpy as np

GOALS = ["Is_LM+", "Is_FE+"]
ALPHA = 0.05


def perm_p(vals, mask, n_perm=5000, seed=0):
    ok = np.isfinite(vals)
    v = vals[ok]
    m = mask[ok]
    n1 = int(m.sum())
    n0 = len(v) - n1
    if n1 == 0 or n0 == 0:
        return 1.0, float("nan")
    obs = v[m].mean() - v[~m].mean()
    rng = np.random.RandomState(seed)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(m)
        d = v[p].mean() - v[~p].mean()
        if abs(d) >= abs(obs) - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_perm + 1), obs


def compare(header, rows, mask, label):
    idx = {h: i for i, h in enumerate(header)}
    alpha = ALPHA / len(GOALS)
    different = False
    for g in GOALS:
        if g not in idx:
            continue
        vals = np.array([num(r[idx[g]]) if idx[g] < len(r) else float("nan")
                         for r in rows], dtype=float)
        p, d = perm_p(vals, mask)
        m1 = np.nanmean(vals[mask]) if mask.any() else float("nan")
        m0 = np.nanmean(vals[~mask]) if (~mask).any() else float("nan")
        print(f"[{label}] {g}: rate in group A={m1:.3f}, group B={m0:.3f}, "
              f"diff={d:.3f}, permutation p={p:.4f}")
        if p < alpha:
            different = True
    return "DIFFERENT" if different else "SAME"


def main():
    header, rows = load(sys.argv[1])
    idx = {h: i for i, h in enumerate(header)}

    named = "SAME"
    if "LOC_method" in idx:
        loc = np.array([num(r[idx["LOC_method"]]) if idx["LOC_method"] < len(r)
                        else float("nan") for r in rows], dtype=float)
        mask = np.where(np.isfinite(loc), loc > 50, False)
        print(f"Rows with LOC_method > 50: {int(mask.sum())}; others: {int((~mask).sum())}")
        named = compare(header, rows, mask, "LOC>50 vs rest")
    else:
        print("LOC_method not found")

    coin = "SAME"
    if "coin" in idx:
        c = np.array([(r[idx["coin"]].strip().lower() == "heads") if idx["coin"] < len(r) else False
                      for r in rows], dtype=bool)
        coin = compare(header, rows, c, "coin heads vs tails")
    else:
        print("coin column not found")

    if named == "DIFFERENT":
        print("Answer: yes, methods over 50 lines differ in smell rates, so the data supports the senior dev.")
    else:
        print("Answer: no clear difference in smell rates between methods over 50 lines and the rest.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
