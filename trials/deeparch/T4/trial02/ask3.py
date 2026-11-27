import sys
import json

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL

ALPHA = 0.01
N_PERM = 20000


def avg_ranks(v):
    order = np.argsort(v, kind="mergesort")
    sv = v[order]
    ranks = np.empty(len(v), dtype=float)
    i = 0
    n = len(v)
    while i < n:
        j = i
        while j + 1 < n and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def perm_test(a, b, seed=0):
    """Two-sided permutation test on mean rank difference (robust to skew)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return 1.0, 0.0
    allv = np.concatenate([a, b])
    r = avg_ranks(allv)
    na = len(a)
    obs = abs(r[:na].mean() - r[na:].mean())
    rng = np.random.RandomState(seed)
    cnt = 0
    for _ in range(N_PERM):
        p = rng.permutation(len(r))
        d = abs(r[p[:na]].mean() - r[p[na:]].mean())
        if d >= obs - 1e-12:
            cnt += 1
    return (cnt + 1.0) / (N_PERM + 1.0), obs


def compare(label, a, b):
    if len(a) < 2 or len(b) < 2:
        print("%s: not enough rows (%d vs %d) -> SAME" % (label, len(a), len(b)))
        return "SAME"
    p, _ = perm_test(a, b)
    verdict = "DIFFERENT" if p < ALPHA else "SAME"
    print("%s: n=%d vs n=%d, mean bill %.4f vs %.4f, median %.4f vs %.4f, p=%.4g -> %s"
          % (label, len(a), len(b), np.mean(a), np.mean(b),
             np.median(a), np.median(b), p, verdict))
    return verdict


def analyse(header, rows):
    goal = header.index(GOAL)
    bi = header.index("batch_size") if "batch_size" in header else None
    ci = header.index("coin") if "coin" in header else None
    named_a, named_b, coin_a, coin_b = [], [], [], []
    for r in rows:
        if len(r) <= goal:
            continue
        y = to_float(r[goal])
        if y is None:
            continue
        if bi is not None and bi < len(r):
            b = to_float(r[bi])
            if b is not None:
                (named_a if b == 1 else named_b).append(y)
        if ci is not None and ci < len(r):
            c = r[ci].strip().lower()
            if c == "heads":
                coin_a.append(y)
            elif c == "tails":
                coin_b.append(y)
    print("Does batch size (1 vs. others) change the training bill?")
    named = compare("batch_size=1 vs other", named_a, named_b)
    coin = compare("coin heads vs tails (control)", coin_a, coin_b)
    return named, coin


def main():
    header, rows = load(sys.argv[1])
    named, coin = analyse(header, rows)
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
