import sys
import json

import numpy as np
from scipy.stats import mannwhitneyu

from ask1 import load
from ask2 import parse_float, GOAL

ALPHA = 0.01


def compare(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 3 or len(b) < 3:
        return "SAME", float("nan")
    p = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    return ("DIFFERENT" if p < ALPHA else "SAME"), p


def describe(name, a, b, la, lb, verdict, p):
    print(f"{name}:")
    for lab, g in ((la, a), (lb, b)):
        if len(g):
            print(f"  {lab}: n={len(g)}, median bill={np.median(g):.4g}, mean={np.mean(g):.4g}")
        else:
            print(f"  {lab}: n=0")
    print(f"  Mann-Whitney p-value: {p:.3g} -> {verdict}")


def analyse(path):
    header, rows = load(path)
    gi = header.index(GOAL)
    bi = header.index("batch_size") if "batch_size" in header else None
    ci = header.index("coin") if "coin" in header else None

    g1, g2, h, t = [], [], [], []
    for r in rows:
        y = parse_float(r[gi]) if len(r) > gi else None
        if y is None:
            continue
        if bi is not None and len(r) > bi:
            b = parse_float(r[bi])
            if b is not None:
                (g1 if b == 1 else g2).append(y)
        if ci is not None and len(r) > ci:
            c = r[ci].strip().lower()
            if c == "heads":
                h.append(y)
            elif c == "tails":
                t.append(y)

    named, pn = compare(g1, g2)
    describe("batch_size == 1 vs other", g1, g2, "batch_size=1", "other", named, pn)
    coin, pc = compare(h, t)
    if ci is not None:
        describe("coin check (heads vs tails)", h, t, "heads", "tails", coin, pc)
    if named == "DIFFERENT":
        print("The data says batch size 1 rows have a genuinely different bill.")
    else:
        print("The data does not show a real difference for batch size 1.")
    return {"named": named, "coin": coin}


def main():
    res = analyse(sys.argv[1])
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
