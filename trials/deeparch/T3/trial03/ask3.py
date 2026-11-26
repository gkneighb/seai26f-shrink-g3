import sys
import csv
import json
import numpy as np

GOAL = "Aws-theano-"
ALPHA = 0.01


def load(path, rows=None):
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        data = list(r)
    if rows:
        data = [data[i] for i in rows if 0 <= i < len(data)]
    return data


def to_float(s):
    try:
        s = s.strip()
        if s == "?" or s == "":
            return None
        return float(s)
    except Exception:
        return None


def mann_whitney_p(a, b):
    try:
        from scipy.stats import mannwhitneyu
        return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except Exception:
        return 1.0


def perm_p(a, b, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    allv = np.concatenate([a, b])
    na = len(a)
    obs = abs(a.mean() - b.mean())
    cnt = 0
    for _ in range(n):
        rng.shuffle(allv)
        if abs(allv[:na].mean() - allv[na:].mean()) >= obs:
            cnt += 1
    return (cnt + 1) / (n + 1)


def compare(a, b, label_a, label_b):
    a = np.array(a, float)
    b = np.array(b, float)
    if len(a) < 2 or len(b) < 2:
        print(f"{label_a} (n={len(a)}) vs {label_b} (n={len(b)}): too few rows to compare")
        return "SAME"
    p1 = mann_whitney_p(a, b)
    p2 = perm_p(a, b)
    print(f"{label_a}: n={len(a)}, mean={a.mean():.4g}, median={np.median(a):.4g}")
    print(f"{label_b}: n={len(b)}, mean={b.mean():.4g}, median={np.median(b):.4g}")
    print(f"  Mann-Whitney p={p1:.4g}, permutation (mean) p={p2:.4g}")
    return "DIFFERENT" if (p1 < ALPHA and p2 < ALPHA) else "SAME"


def split_named(data):
    a, b = [], []
    for row in data:
        g = to_float(row.get(GOAL, "?"))
        bs = to_float(row.get("batch_size", "?"))
        if g is None or bs is None:
            continue
        (a if bs == 1 else b).append(g)
    return a, b


def split_coin(data):
    a, b = [], []
    for row in data:
        g = to_float(row.get(GOAL, "?"))
        c = (row.get("coin") or "").strip().lower()
        if g is None:
            continue
        if c == "heads":
            a.append(g)
        elif c == "tails":
            b.append(g)
    return a, b


def main():
    path = sys.argv[1]
    rows = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    data = load(path, rows)

    print("Question: does batch_size == 1 change the training bill (Aws-theano-, lower is better)?")
    a, b = split_named(data)
    named = compare(a, b, "batch_size=1", "other batch sizes")
    if len(a) and len(b):
        d = np.mean(a) - np.mean(b)
        print(f"  Mean bill difference (batch 1 minus others): {d:.4g}")
    print(f"Verdict: batch_size=1 vs others is {named}")

    print("\nCheck: coin heads vs tails")
    ca, cb = split_coin(data)
    coin = compare(ca, cb, "heads", "tails")
    print(f"Check verdict: {coin}")

    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
