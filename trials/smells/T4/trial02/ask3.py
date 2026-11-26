import json
import sys

import numpy as np

from ask1 import load, to_num

GOALS = ["Is_LM+", "Is_FE+"]


def perm_p(a, b, rng, n_perm=4000):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return 1.0
    allv = np.concatenate([a, b])
    obs = abs(a.mean() - b.mean())
    na = len(a)
    total = allv.sum()
    n = len(allv)
    count = 0
    for _ in range(n_perm):
        idx = rng.permutation(n)[:na]
        sa = allv[idx].sum()
        d = abs(sa / na - (total - sa) / (n - na))
        if d >= obs - 1e-12:
            count += 1
    return (count + 1) / (n_perm + 1)


def compare(label, mask_a, mask_b, G, names, rng, alpha=0.05):
    verdict = "SAME"
    print(f"\n{label}: group A n={int(mask_a.sum())}, group B n={int(mask_b.sum())}")
    for j, name in enumerate(names):
        ok = ~np.isnan(G[:, j])
        a = G[mask_a & ok, j]
        b = G[mask_b & ok, j]
        if len(a) < 2 or len(b) < 2:
            print(f"  {name}: not enough data")
            continue
        p = perm_p(a, b, rng)
        print(f"  {name}: rate A={a.mean():.3f}, rate B={b.mean():.3f}, p={p:.4f}")
        if p < alpha / len(names):
            verdict = "DIFFERENT"
    print(f"  -> {verdict}")
    return verdict


def analyse(path):
    header, rows = load(path)
    rng = np.random.default_rng(0)

    def cell(r, i):
        return r[i] if i < len(r) else "?"

    gi = [header.index(g) for g in GOALS if g in header]
    names = [header[i] for i in gi]
    G = np.array([[to_num(cell(r, i)) for i in gi] for r in rows], dtype=float)

    result = {"named": "SAME", "coin": "SAME"}

    if "LOC_method" in header:
        li = header.index("LOC_method")
        loc = np.array([to_num(cell(r, li)) for r in rows], dtype=float)
        valid = ~np.isnan(loc)
        big = valid & (loc > 50)
        small = valid & (loc <= 50)
        result["named"] = compare("LOC_method > 50 vs <= 50", big, small, G, names, rng)

    if "coin" in header:
        ci = header.index("coin")
        c = np.array([cell(r, ci).strip().lower() for r in rows])
        result["coin"] = compare("coin heads vs tails", c == "heads", c == "tails",
                                 G, names, rng)

    if result["named"] == "DIFFERENT":
        print("\nThe data supports the senior dev: methods over 50 lines differ in smell rates.")
    else:
        print("\nThe data does not show a real difference for the 50-line threshold.")
    return result


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    result = analyse(sys.argv[1])
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
