import sys
import json

import numpy as np

from ask1 import load
from ask2 import goal_value, is_missing, GOAL


def rank(a):
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a))
    sa = a[order]
    i = 0
    n = len(a)
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return ranks


def perm_test(a, b, n_perm=20000, seed=0):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return 1.0, float("nan")
    allv = np.concatenate([a, b])
    r = rank(allv)
    na = len(a)
    obs = abs(r[:na].mean() - r[na:].mean())
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(len(r))
        d = abs(r[p[:na]].mean() - r[p[na:]].mean())
        if d >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_perm + 1), obs


def compare(name, a, b, alpha=0.01):
    p, _ = perm_test(a, b)
    verdict = "DIFFERENT" if p < alpha else "SAME"
    if len(a) and len(b):
        print(f"{name}: n={len(a)} vs n={len(b)}; median bill {np.median(a):.4g} vs {np.median(b):.4g}; "
              f"mean {np.mean(a):.4g} vs {np.mean(b):.4g}; permutation p={p:.4g} -> {verdict}")
    else:
        print(f"{name}: not enough data -> {verdict}")
    return verdict


def main(path, subset=None):
    header, rows = load(path)
    gi = header.index(GOAL)
    s = set(subset) if subset else None
    bi = header.index("batch_size")
    ci = header.index("coin") if "coin" in header else None

    g1, g2, h, t = [], [], [], []
    for i, r in enumerate(rows):
        if not r or all(c.strip() == "" for c in r):
            continue
        if s is not None and i not in s:
            continue
        y = goal_value(r, gi)
        if y is None:
            continue
        if bi < len(r) and not is_missing(r[bi]):
            try:
                b = float(r[bi])
                (g1 if b == 1 else g2).append(y)
            except ValueError:
                pass
        if ci is not None and ci < len(r):
            c = r[ci].strip().lower()
            if c == "heads":
                h.append(y)
            elif c == "tails":
                t.append(y)

    named = compare("batch_size 1 vs others", g1, g2)
    if ci is None:
        print("No coin column found.")
        coin = "SAME"
    else:
        coin = compare("coin heads vs tails", h, t)
    if named == "DIFFERENT":
        lower = np.median(g1) < np.median(g2)
        print("Batch size 1 gives a " + ("cheaper" if lower else "more expensive") + " bill: the data agrees it matters.")
    else:
        print("No reliable difference in bill between batch size 1 and the rest.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        sys.exit(1)
    sub = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    main(sys.argv[1], sub)
