import sys
import json

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL


def groups(header, rows, key, pred):
    gi = header.index(GOAL)
    ki = header.index(key)
    a, b = [], []
    for r in rows:
        if len(r) <= max(gi, ki):
            continue
        y = to_float(r[gi])
        if y is None:
            continue
        raw = r[ki].strip()
        if raw == "?" or raw == "":
            continue
        g = pred(raw)
        if g is None:
            continue
        (a if g else b).append(y)
    return np.array(a, dtype=float), np.array(b, dtype=float)


def compare(a, b, alpha=0.01):
    if len(a) < 3 or len(b) < 3:
        return "SAME", None
    from scipy.stats import mannwhitneyu
    try:
        p = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except ValueError:
        return "SAME", 1.0
    return ("DIFFERENT" if p < alpha else "SAME"), p


def batch_pred(raw):
    v = to_float(raw)
    if v is None:
        return None
    return v == 1.0


def coin_pred(raw):
    s = raw.lower()
    if s == "heads":
        return True
    if s == "tails":
        return False
    return None


def report(name, a, b, verdict, p):
    print(f"{name}: n={len(a)} vs n={len(b)}")
    if len(a) and len(b):
        print(f"  mean bill {a.mean():.4f} vs {b.mean():.4f}; "
              f"median {np.median(a):.4f} vs {np.median(b):.4f}")
    ptxt = "n/a" if p is None else f"{p:.4g}"
    print(f"  Mann-Whitney p = {ptxt} -> {verdict}")


def main():
    path = sys.argv[1]
    header, rows = load(path)
    a, b = groups(header, rows, "batch_size", batch_pred)
    named, p1 = compare(a, b)
    report("batch_size == 1 vs other", a, b, named, p1)
    coin = "SAME"
    if "coin" in header:
        a2, b2 = groups(header, rows, "coin", coin_pred)
        coin, p2 = compare(a2, b2)
        report("coin heads vs tails", a2, b2, coin, p2)
    if named == "DIFFERENT":
        print("The data agrees: batch size 1 runs have a different bill.")
    else:
        print("The data does not show a real difference for batch size 1.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
