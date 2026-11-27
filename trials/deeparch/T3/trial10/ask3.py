import csv
import sys
import json
import numpy as np


def load(path, rows=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        data = [row for row in r if row]
    if rows:
        data = [data[i] for i in rows if 0 <= i < len(data)]
    return header, data


def is_one(v):
    try:
        return float(v) == 1.0
    except ValueError:
        return False


def rank(x):
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def perm_test(a, b, n=20000, seed=0):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return 1.0
    allv = np.concatenate([a, b])
    rk = rank(allv)
    na = len(a)
    obs = rk[:na].sum()
    mean = na * (len(allv) + 1) / 2
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n):
        p = rng.permutation(len(allv))
        s = rk[p[:na]].sum()
        if abs(s - mean) >= abs(obs - mean) - 1e-9:
            cnt += 1
    return (cnt + 1) / (n + 1)


def compare(name, a, b, label_a, label_b):
    p = perm_test(a, b)
    verdict = "DIFFERENT" if p < 0.01 else "SAME"
    ma = np.mean(a) if len(a) else float("nan")
    mb = np.mean(b) if len(b) else float("nan")
    meda = np.median(a) if len(a) else float("nan")
    medb = np.median(b) if len(b) else float("nan")
    print(f"{name}: {label_a} n={len(a)} mean={ma:.4g} median={meda:.4g} | "
          f"{label_b} n={len(b)} mean={mb:.4g} median={medb:.4g} | "
          f"rank permutation p={p:.4g} -> {verdict}")
    return verdict


def main():
    path = sys.argv[1]
    rows = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, data = load(path, rows)
    idx = {h: i for i, h in enumerate(header)}
    t = idx["Aws-theano-"]
    out = {"named": "SAME", "coin": "SAME"}

    def get(col, pred_a):
        a, b = [], []
        c = idx[col]
        for row in data:
            if len(row) <= max(c, t):
                continue
            if row[t].strip() in ("?", "") or row[c].strip() == "?":
                continue
            try:
                y = float(row[t])
            except ValueError:
                continue
            (a if pred_a(row[c].strip()) else b).append(y)
        return a, b

    print("Goal: Aws-theano- (training bill, lower is better).")
    a, b = get("batch_size", is_one)
    out["named"] = compare("batch_size=1 vs others", a, b, "batch=1", "other")
    if out["named"] == "DIFFERENT":
        print("The data agrees: batch size 1 bills differ from the rest "
              f"({'lower' if np.mean(a) < np.mean(b) else 'higher'} for batch size 1).")
    else:
        print("The data does not show a clear batch-size-1 effect on the bill.")
    if "coin" in idx:
        a, b = get("coin", lambda v: v == "heads")
        out["coin"] = compare("coin heads vs tails", a, b, "heads", "tails")
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
