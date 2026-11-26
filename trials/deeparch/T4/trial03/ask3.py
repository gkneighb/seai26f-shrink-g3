import sys
import json

import numpy as np

from ask1 import load, find_goal, parse
from ask2 import to_float


def rank(a):
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    sa = a[order]
    i = 0
    n = len(a)
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def perm_test(a, b, nperm=5000, seed=0):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 3 or len(b) < 3:
        return 1.0, float("nan")
    allv = np.concatenate([a, b])
    r = rank(allv)
    na = len(a)
    obs = r[:na].mean() - r[na:].mean()
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(nperm):
        p = rng.permutation(len(r))
        d = r[p[:na]].mean() - r[p[na:]].mean()
        if abs(d) >= abs(obs) - 1e-12:
            cnt += 1
    return (cnt + 1) / (nperm + 1), obs


def compare(label, a, b):
    p, _ = perm_test(a, b)
    verdict = "DIFFERENT" if p < 0.01 else "SAME"
    if len(a) and len(b):
        print(f"{label}: n={len(a)} vs {len(b)}; mean bill {np.mean(a):.4f} vs {np.mean(b):.4f}; "
              f"median {np.median(a):.4f} vs {np.median(b):.4f}; permutation p={p:.4f} -> {verdict}")
    else:
        print(f"{label}: a group is empty -> {verdict}")
    return verdict


def analyse(path):
    header, rows = load(path)
    gi = find_goal(header)
    vals = parse(rows, gi)
    out = {}

    bi = header.index("batch_size") if "batch_size" in header else None
    if bi is not None:
        a, b = [], []
        for idx, v in vals:
            x = to_float(rows[idx][bi]) if bi < len(rows[idx]) else None
            if x is None:
                continue
            (a if x == 1 else b).append(v)
        out["named"] = compare("batch_size=1 vs others", a, b)
    else:
        out["named"] = "SAME"

    if "coin" in header:
        ci = header.index("coin")
        h, t = [], []
        for idx, v in vals:
            if ci >= len(rows[idx]):
                continue
            c = rows[idx][ci].strip().lower()
            if c == "heads":
                h.append(v)
            elif c == "tails":
                t.append(v)
        out["coin"] = compare("coin heads vs tails", h, t)
    else:
        out["coin"] = "SAME"

    if out["named"] == "DIFFERENT":
        print("The data says batch size 1 really does change the bill.")
    else:
        print("The data does not show a real difference for batch size 1.")
    return out


def main():
    out = analyse(sys.argv[1])
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
