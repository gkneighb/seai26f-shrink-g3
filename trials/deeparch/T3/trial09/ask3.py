import sys
import csv
import json
import numpy as np


def load(path, rows=None):
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        data = list(r)
    if rows:
        data = [data[i] for i in rows if 0 <= i < len(data)]
    return data


def tofloat(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def rank(x):
    from scipy.stats import rankdata
    return rankdata(x)


def perm_test(a, b, n=20000, seed=0):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return 1.0
    allv = rank(np.concatenate([a, b]))
    na = len(a)
    obs = abs(allv[:na].mean() - allv[na:].mean())
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n):
        p = rng.permutation(allv)
        if abs(p[:na].mean() - p[na:].mean()) >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n + 1)


def compare(data, flag, goal, label):
    a, b = [], []
    for row in data:
        y = tofloat(row.get(goal))
        if y is None or flag(row) is None:
            continue
        (a if flag(row) else b).append(y)
    if len(a) < 2 or len(b) < 2:
        print(f"{label}: not enough data (n={len(a)} vs {len(b)})")
        return "SAME"
    p = perm_test(a, b)
    print(f"{label}: n={len(a)} vs {len(b)}; mean bill {np.mean(a):.4g} vs {np.mean(b):.4g}; "
          f"median {np.median(a):.4g} vs {np.median(b):.4g}; permutation p={p:.4g}")
    return "DIFFERENT" if p < 0.01 else "SAME"


def main():
    path = sys.argv[1]
    rows = [int(x) for x in sys.argv[2:]] or None
    data = load(path, rows)
    goal = "Aws-theano-"

    def bs(row):
        v = tofloat(row.get("batch_size"))
        if v is None:
            return None
        return v == 1

    named = compare(data, bs, goal, "batch_size=1 vs others (lower bill is better)")

    coin = "SAME"
    if data and "coin" in data[0]:
        def cf(row):
            c = (row.get("coin") or "").strip().lower()
            if c == "heads":
                return True
            if c == "tails":
                return False
            return None
        coin = compare(data, cf, goal, "coin heads vs tails (check)")

    if named == "DIFFERENT":
        print("The data says batch size 1 does change the bill.")
    else:
        print("The data does not show a real bill difference for batch size 1.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
