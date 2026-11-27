import csv
import sys
import json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        return rd.fieldnames, list(rd)


def tofloat(s):
    try:
        if s is None or s.strip() == "?" or s.strip() == "":
            return None
        return float(s)
    except ValueError:
        return None


def perm_test(a, b, n_perm=20000, seed=0):
    """Permutation test on mean rank difference (robust to skewed bills)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    allv = np.concatenate([a, b])
    ranks = np.empty(len(allv))
    order = np.argsort(allv, kind="mergesort")
    sorted_v = allv[order]
    r = np.empty(len(allv))
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        r[i:j + 1] = (i + j) / 2.0 + 1
        i = j + 1
    ranks[order] = r
    na = len(a)
    obs = abs(ranks[:na].mean() - ranks[na:].mean())
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(len(ranks))
        d = abs(ranks[p[:na]].mean() - ranks[p[na:]].mean())
        if d >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def compare(ya, yb, label, alpha=0.01):
    if len(ya) < 3 or len(yb) < 3:
        print(f"{label}: not enough rows in a group ({len(ya)} vs {len(yb)}).")
        return "SAME"
    p = perm_test(ya, yb)
    print(f"{label}: n={len(ya)} vs n={len(yb)}; "
          f"mean bill {np.mean(ya):.4g} vs {np.mean(yb):.4g}; "
          f"median {np.median(ya):.4g} vs {np.median(yb):.4g}; p={p:.4g}")
    return "DIFFERENT" if p < alpha else "SAME"


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goal = "Aws-theano-"
    ya, yb, ca, cb = [], [], [], []
    has_coin = "coin" in header
    for r in rows:
        y = tofloat(r.get(goal))
        if y is None:
            continue
        bs = tofloat(r.get("batch_size"))
        if bs is not None:
            (ya if bs == 1 else yb).append(y)
        if has_coin:
            c = (r.get("coin") or "").strip().lower()
            if c == "heads":
                ca.append(y)
            elif c == "tails":
                cb.append(y)

    named = compare(ya, yb, "batch_size==1 vs other")
    coin = compare(ca, cb, "coin heads vs tails") if has_coin else "SAME"

    if named == "DIFFERENT":
        direction = "lower" if np.mean(ya) < np.mean(yb) else "higher"
        print(f"Yes: the bill for batch_size 1 is significantly {direction} than for other batch sizes.")
    else:
        print("No clear evidence that batch_size 1 changes the bill versus other sizes.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
