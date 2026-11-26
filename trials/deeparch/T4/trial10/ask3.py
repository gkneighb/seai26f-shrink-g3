import sys
import json

import numpy as np
from scipy.stats import mannwhitneyu

from ask1 import load
from ask2 import to_float, GOAL


def compare(a, b, alpha=0.01):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return "SAME", 1.0
    try:
        p = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except ValueError:
        p = 1.0
    return ("DIFFERENT" if p < alpha else "SAME"), p


def describe(name, a, b, verdict, p):
    ma = float(np.mean(a)) if len(a) else float("nan")
    mb = float(np.mean(b)) if len(b) else float("nan")
    da = float(np.median(a)) if len(a) else float("nan")
    db = float(np.median(b)) if len(b) else float("nan")
    print(f"{name}: n={len(a)} vs n={len(b)}; mean bill {ma:.4f} vs {mb:.4f}; "
          f"median {da:.4f} vs {db:.4f}; Mann-Whitney p={p:.4g} -> {verdict}")


def main():
    path = sys.argv[1]
    header, rows = load(path)
    g = header.index(GOAL)
    bi = header.index("batch_size")
    ci = header.index("coin") if "coin" in header else None

    one, other, heads, tails = [], [], [], []
    for r in rows:
        if len(r) <= g:
            continue
        y = to_float(r[g])
        if y is None:
            continue
        b = to_float(r[bi]) if len(r) > bi else None
        if b is not None:
            (one if b == 1 else other).append(y)
        if ci is not None and len(r) > ci:
            c = r[ci].strip().lower()
            if c == "heads":
                heads.append(y)
            elif c == "tails":
                tails.append(y)

    named, p1 = compare(one, other)
    describe("batch_size == 1 vs others", one, other, named, p1)
    coin, p2 = compare(heads, tails)
    describe("coin heads vs tails (check)", heads, tails, coin, p2)

    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
