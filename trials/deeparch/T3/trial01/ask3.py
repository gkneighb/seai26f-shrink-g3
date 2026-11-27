import sys
import csv
import json
import numpy as np


def load(path, keep=None):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if keep is not None:
        keep = set(keep)
        rows = [r for i, r in enumerate(rows) if i in keep]
    return rows


def to_float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def rank(a):
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a))
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return ranks


def perm_test(x, y, n_perm=10000, seed=0):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    allv = np.concatenate([x, y])
    nx = len(x)
    rng = np.random.default_rng(seed)
    out = {}
    for name, vals in (("mean", allv), ("rank", rank(allv))):
        obs = abs(vals[:nx].mean() - vals[nx:].mean())
        cnt = 0
        for _ in range(n_perm):
            p = rng.permutation(vals)
            if abs(p[:nx].mean() - p[nx:].mean()) >= obs - 1e-12:
                cnt += 1
        out[name] = (cnt + 1) / (n_perm + 1)
    return out


def compare(rows, target, is_a, label_a, label_b, group_col):
    a, b = [], []
    for r in rows:
        v = to_float(r.get(target))
        g = r.get(group_col)
        if v is None or g is None or g.strip() == "?":
            continue
        (a if is_a(g.strip()) else b).append(v)
    print(f"Group {label_a}: n={len(a)}, mean={np.mean(a) if a else float('nan'):.4g}, "
          f"median={np.median(a) if a else float('nan'):.4g}")
    print(f"Group {label_b}: n={len(b)}, mean={np.mean(b) if b else float('nan'):.4g}, "
          f"median={np.median(b) if b else float('nan'):.4g}")
    if len(a) < 3 or len(b) < 3:
        print("Too few rows in one group to tell: treating as SAME.")
        return "SAME"
    p = perm_test(a, b)
    print(f"Permutation p-values: means p={p['mean']:.4f}, ranks p={p['rank']:.4f}")
    diff = p["mean"] < 0.05 and p["rank"] < 0.05
    return "DIFFERENT" if diff else "SAME"


def main():
    path = sys.argv[1]
    keep = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    rows = load(path, keep)
    target = "Aws-theano-"

    print("Question: does batch_size drive the bill (Aws-theano-, lower is better)?")
    print("Comparing batch_size == 1 against all other batch sizes.")

    def is_one(g):
        v = to_float(g)
        return v == 1.0 if v is not None else False

    named = compare(rows, target, is_one, "batch_size=1", "other", "batch_size")
    print("Verdict on batch size:", named)

    coin = "SAME"
    if rows and "coin" in rows[0]:
        print("\nCheck: coin = heads vs tails")
        coin = compare(rows, target, lambda g: g.lower() == "heads", "heads", "tails", "coin")
        print("Verdict on coin:", coin)

    if named == "DIFFERENT":
        print("\nThe data agree: the bill differs between batch size 1 and the rest.")
    else:
        print("\nThe data do not show a real difference in bill for batch size 1 vs the rest.")

    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
