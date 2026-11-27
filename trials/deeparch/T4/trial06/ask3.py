import json
import sys

import numpy as np

from ask1 import load, to_float


def compare(a, b, alpha=0.01):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    if len(a) < 3 or len(b) < 3:
        return "SAME", float("nan"), float("nan")
    from scipy.stats import mannwhitneyu
    p = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    # permutation test on the difference in means as a second opinion
    rng = np.random.default_rng(0)
    allv = np.concatenate([a, b])
    obs = abs(a.mean() - b.mean())
    cnt = 0
    n = 5000
    for _ in range(n):
        rng.shuffle(allv)
        if abs(allv[:len(a)].mean() - allv[len(a):].mean()) >= obs:
            cnt += 1
    pp = (cnt + 1) / (n + 1)
    verdict = "DIFFERENT" if (p < alpha and pp < alpha) else "SAME"
    return verdict, p, pp


def describe(name, a, b, la, lb):
    for lab, v in ((la, a), (lb, b)):
        if len(v):
            print(f"  {name} {lab}: n={len(v)}, mean bill={np.mean(v):.4g}, "
                  f"median={np.median(v):.4g}")
        else:
            print(f"  {name} {lab}: n=0")


def analyse(path, subset=None):
    header, rows = load(path)
    gi = header.index("Aws-theano-")
    bi = header.index("batch_size")
    ci = header.index("coin") if "coin" in header else None
    g1, g2, h, t = [], [], [], []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        if gi >= len(r):
            continue
        y = to_float(r[gi])
        if y is None:
            continue
        b = to_float(r[bi]) if bi < len(r) else None
        if b is not None:
            (g1 if b == 1 else g2).append(y)
        if ci is not None and ci < len(r):
            c = r[ci].strip().lower()
            if c == "heads":
                h.append(y)
            elif c == "tails":
                t.append(y)
    vn, p1, q1 = compare(g1, g2)
    vc, p2, q2 = compare(h, t)
    print("Batch size 1 vs all other batch sizes (training bill, lower is better):")
    describe("batch", g1, g2, "size 1", "others")
    print(f"  Mann-Whitney p={p1:.3g}, permutation p={q1:.3g} -> {vn}")
    print("Check: coin heads vs tails:")
    describe("coin", h, t, "heads", "tails")
    print(f"  Mann-Whitney p={p2:.3g}, permutation p={q2:.3g} -> {vc}")
    if vn == "DIFFERENT":
        print("The data agree: batch size 1 runs have a different bill from the rest.")
    else:
        print("The data do not show a real difference for batch size 1.")
    print("RESULT " + json.dumps({"named": vn, "coin": vc}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    analyse(sys.argv[1], subset)


if __name__ == "__main__":
    main()
