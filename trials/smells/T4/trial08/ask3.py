import sys
import json

import numpy as np

from ask1 import load, num


def perm_p(a, b, n_perm=4000, seed=0):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return 1.0
    obs = abs(a.mean() - b.mean())
    allv = np.concatenate([a, b])
    na = len(a)
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(allv)
        d = abs(p[:na].mean() - p[na:].mean())
        if d >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def compare(header, rows, labels, goals, idx, name_a, name_b):
    """labels: list of 'a'/'b'/None per row. Returns verdict and details."""
    details = {}
    alpha = 0.05 / max(1, len(goals))
    different = False
    for g in goals:
        gi = idx[g]
        a, b = [], []
        for r, lab in zip(rows, labels):
            if lab is None or gi >= len(r):
                continue
            v = num(r[gi])
            if v is None:
                continue
            v = 1.0 if v > 0 else 0.0
            (a if lab == "a" else b).append(v)
        p = perm_p(a, b)
        ra = float(np.mean(a)) if a else float("nan")
        rb = float(np.mean(b)) if b else float("nan")
        details[g] = (len(a), ra, len(b), rb, p)
        print(f"  {g}: {name_a} rate={ra:.3f} (n={len(a)}), "
              f"{name_b} rate={rb:.3f} (n={len(b)}), p={p:.4f}")
        if p < alpha:
            different = True
    return "DIFFERENT" if different else "SAME"


def main():
    header, rows = load(sys.argv[1])
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+")]

    labels = []
    li = idx.get("LOC_method")
    for r in rows:
        v = num(r[li]) if li is not None and li < len(r) else None
        if v is None:
            labels.append(None)
        else:
            labels.append("a" if v > 50 else "b")
    print("Methods with LOC > 50 vs. the rest:")
    named = compare(header, rows, labels, goals, idx, "LOC>50", "LOC<=50")
    print(f"Verdict: {named}")

    coin = "SAME"
    if "coin" in idx:
        ci = idx["coin"]
        clabels = []
        for r in rows:
            s = r[ci].strip().lower() if ci < len(r) else ""
            clabels.append("a" if s == "heads" else "b" if s == "tails" else None)
        print("Check: coin heads vs. tails:")
        coin = compare(header, rows, clabels, goals, idx, "heads", "tails")
        print(f"Verdict: {coin}")

    if named == "DIFFERENT":
        print("The data backs the senior dev: methods over 50 lines differ in smell rate.")
    else:
        print("The data does not show a real difference for the 50-line rule.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
