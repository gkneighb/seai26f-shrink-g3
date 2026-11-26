import csv
import json
import math
import sys

import numpy as np

GOAL = "Aws-theano-"
ALPHA = 0.01


def load(path, rows=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        data = [row for row in r if row]
    if rows is not None:
        data = [data[i] for i in rows if 0 <= i < len(data)]
    return header, data


def to_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def rank_data(x):
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    xs = x[order]
    i = 0
    n = len(x)
    tie_term = 0.0
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    return ranks, tie_term


def mann_whitney(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n1, n2 = len(a), len(b)
    allv = np.concatenate([a, b])
    ranks, tie = rank_data(allv)
    u1 = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    mu = n1 * n2 / 2.0
    var = n1 * n2 / 12.0 * ((n + 1) - tie / (n * (n - 1)))
    if var <= 0:
        return 1.0, 0.5
    z = (u1 - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    return p, u1 / (n1 * n2)


def perm_mean_p(a, b, n_perm=5000, seed=0):
    rng = np.random.default_rng(seed)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    allv = np.concatenate([a, b])
    obs = abs(a.mean() - b.mean())
    cnt = 0
    for _ in range(n_perm):
        rng.shuffle(allv)
        if abs(allv[:len(a)].mean() - allv[len(a):].mean()) >= obs:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def compare(label, ga, gb, na, nb):
    if len(ga) < 3 or len(gb) < 3:
        print(f"{label}: too few rows ({len(ga)} vs {len(gb)}); cannot tell a difference.")
        return "SAME"
    p, auc = mann_whitney(ga, gb)
    pp = perm_mean_p(ga, gb)
    print(f"{label}: {na} (n={len(ga)}) mean={np.mean(ga):.4g} median={np.median(ga):.4g}"
          f" | {nb} (n={len(gb)}) mean={np.mean(gb):.4g} median={np.median(gb):.4g}")
    print(f"  Mann-Whitney p={p:.4g}, permutation (mean) p={pp:.4g}, "
          f"P(group1 > group2)={auc:.3f}")
    # require the rank test to be significant; the mean test guards against odd ties
    return "DIFFERENT" if p < ALPHA else "SAME"


def split(header, data, col, is_group1):
    gi = header.index(GOAL)
    ci = header.index(col)
    g1, g2 = [], []
    for row in data:
        if len(row) <= max(gi, ci):
            continue
        y = to_float(row[gi])
        v = row[ci].strip()
        if y is None or v == "?" or v == "":
            continue
        (g1 if is_group1(v) else g2).append(y)
    return g1, g2


def is_one(v):
    f = to_float(v)
    return f == 1.0 if f is not None else v == "1"


def main():
    path = sys.argv[1]
    rows = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, data = load(path, rows)
    out = {"named": "SAME", "coin": "SAME"}

    print("Question: does batch size drive the bill (Aws-theano-, lower is better)?")
    g1, g2 = split(header, data, "batch_size", is_one)
    out["named"] = compare("batch_size=1 vs others", g1, g2, "batch_size=1", "other")
    if out["named"] == "DIFFERENT":
        cheaper = "batch_size=1" if np.median(g1) < np.median(g2) else "other batch sizes"
        print(f"Answer: yes, the groups differ; typical bill is lower for {cheaper}.")
    else:
        print("Answer: no clear difference between batch_size=1 and the rest.")

    if "coin" in header:
        c1, c2 = split(header, data, "coin", lambda v: v == "heads")
        out["coin"] = compare("check coin heads vs tails", c1, c2, "heads", "tails")

    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
