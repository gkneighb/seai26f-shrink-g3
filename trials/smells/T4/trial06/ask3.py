import sys
import json
import numpy as np

from ask1 import load
from ask2 import to_float


def permutation_p(x, mask, n_perm=4000, seed=0):
    a = x[mask]
    b = x[~mask]
    if len(a) == 0 or len(b) == 0:
        return 1.0
    obs = abs(a.mean() - b.mean())
    rng = np.random.RandomState(seed)
    k = len(a)
    n = len(x)
    count = 0
    for _ in range(n_perm):
        idx = rng.permutation(n)
        d = abs(x[idx[:k]].mean() - x[idx[k:]].mean())
        if d >= obs - 1e-12:
            count += 1
    return (count + 1) / (n_perm + 1)


def compare(header, rows, mask, valid, label_a, label_b):
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    valid = np.array(valid, dtype=bool)
    mask = np.array(mask, dtype=bool)
    results = {}
    alpha = 0.05 / max(1, len(goals))
    different = False
    for gi in goals:
        vals = np.array([to_float(r[gi]) if gi < len(r) else float("nan")
                         for r in rows], dtype=float)
        ok = valid & ~np.isnan(vals)
        x = vals[ok]
        m = mask[ok]
        if m.sum() == 0 or (~m).sum() == 0:
            p = 1.0
            ra = rb = float("nan")
        else:
            p = permutation_p(x, m)
            ra = float(x[m].mean())
            rb = float(x[~m].mean())
        results[header[gi]] = (ra, rb, p, int(m.sum()), int((~m).sum()))
        if p < alpha:
            different = True
        print(f"  {header[gi]}: {label_a} rate={ra:.3f} (n={int(m.sum())}), "
              f"{label_b} rate={rb:.3f} (n={int((~m).sum())}), p={p:.4f}")
    return "DIFFERENT" if different else "SAME"


def named_check(header, rows):
    i = header.index("LOC_method")
    loc = np.array([to_float(r[i]) if i < len(r) else float("nan") for r in rows])
    valid = ~np.isnan(loc)
    mask = np.where(valid, loc > 50, False)
    print("LOC_method > 50 vs <= 50:")
    return compare(header, rows, mask, valid, ">50", "<=50")


def coin_check(header, rows):
    if "coin" not in header:
        return "SAME"
    i = header.index("coin")
    vals = [r[i].strip().lower() if i < len(r) else "" for r in rows]
    mask = np.array([v == "heads" for v in vals])
    valid = np.array([v in ("heads", "tails") for v in vals])
    print("coin heads vs tails (check):")
    return compare(header, rows, mask, valid, "heads", "tails")


def main():
    header, rows = load(sys.argv[1])
    named = named_check(header, rows)
    coin = coin_check(header, rows)
    if named == "DIFFERENT":
        print("The data backs the senior dev: methods over 50 lines differ in smell rates.")
    else:
        print("The data does not show a real difference for methods over 50 lines.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
