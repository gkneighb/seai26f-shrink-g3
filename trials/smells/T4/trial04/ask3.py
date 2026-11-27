import sys
import json

from ask1 import load, to_float


def perm_p(a, b, n_perm=5000, seed=0):
    import numpy as np
    pooled = np.concatenate([a, b])
    n1 = len(a)
    obs = abs(a.mean() - b.mean())
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        p = rng.permutation(pooled)
        if abs(p[:n1].mean() - p[n1:].mean()) >= obs - 1e-12:
            count += 1
    return (count + 1) / (n_perm + 1)


def compare(header, rows, mask_a, mask_b, label_a, label_b, alpha=0.05):
    import numpy as np
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    verdict = "SAME"
    print(f"Comparing {label_a} (n={int(mask_a.sum())}) vs {label_b} (n={int(mask_b.sum())})")
    if mask_a.sum() < 2 or mask_b.sum() < 2:
        print("  too few rows in a group; treated as SAME")
        return verdict
    thr = alpha / max(len(goals), 1)
    for g in goals:
        y = np.array([to_float(r[g]) if g < len(r) else float("nan") for r in rows])
        a = y[mask_a & ~np.isnan(y)]
        b = y[mask_b & ~np.isnan(y)]
        if len(a) < 2 or len(b) < 2:
            continue
        p = perm_p(a, b)
        print(f"  {header[g]}: rate {label_a}={a.mean():.3f}, {label_b}={b.mean():.3f}, p={p:.4f}")
        if p < thr:
            verdict = "DIFFERENT"
    print(f"  -> {verdict}")
    return verdict


def analyse(path):
    import numpy as np
    header, rows = load(path)
    out = {}
    if "LOC_method" in header:
        li = header.index("LOC_method")
        loc = np.array([to_float(r[li]) if li < len(r) else float("nan") for r in rows])
        valid = ~np.isnan(loc)
        big = valid & (loc > 50)
        small = valid & (loc <= 50)
        out["named"] = compare(header, rows, big, small, "LOC>50", "LOC<=50")
    else:
        out["named"] = "SAME"
    if "coin" in header:
        ci = header.index("coin")
        vals = [r[ci].strip().lower() if ci < len(r) else "" for r in rows]
        heads = np.array([v == "heads" for v in vals])
        tails = np.array([v == "tails" for v in vals])
        out["coin"] = compare(header, rows, heads, tails, "heads", "tails")
    else:
        out["coin"] = "SAME"
    return out


def main():
    path = sys.argv[1]
    out = analyse(path)
    if out["named"] == "DIFFERENT":
        print("The data supports the senior dev: methods over 50 lines differ in smell rate.")
    else:
        print("The data does not clearly support the senior dev: no real difference found.")
    print("RESULT " + json.dumps({"named": out["named"], "coin": out["coin"]}))


if __name__ == "__main__":
    main()
