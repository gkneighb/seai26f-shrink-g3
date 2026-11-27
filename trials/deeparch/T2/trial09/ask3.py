import sys
import math
import json
import statistics

from ask1 import load, to_num

GOAL = "Aws-theano-"
ALPHA = 0.01


def mann_whitney(a, b):
    n1, n2 = len(a), len(b)
    if n1 < 3 or n2 < 3:
        return 1.0
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b], key=lambda t: t[0])
    n = len(allv)
    ranks = [0.0] * n
    tie_term = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and allv[j + 1][0] == allv[i][0]:
            j += 1
        r = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[k] = r
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    r1 = sum(r for r, (_, g) in zip(ranks, allv) if g == 0)
    u = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    var = n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1)))
    if var <= 0:
        return 1.0
    diff = abs(u - mu) - 0.5
    z = max(diff, 0.0) / math.sqrt(var)
    return math.erfc(z / math.sqrt(2))


def describe(name, vals):
    if not vals:
        print(f"  {name}: no rows")
        return
    print(f"  {name}: n={len(vals)} mean={statistics.mean(vals):.4g} "
          f"median={statistics.median(vals):.4g}")


def compare(label, ga, gb, na, nb):
    print(f"{label}")
    describe(na, ga)
    describe(nb, gb)
    p = mann_whitney(ga, gb)
    verdict = "DIFFERENT" if p < ALPHA else "SAME"
    print(f"  Mann-Whitney p-value = {p:.4g} -> {verdict}")
    return verdict


def run(path, subset=None):
    header, rows = load(path)
    header = [h.strip() for h in header]
    gi = header.index(GOAL)
    bi = header.index("batch_size") if "batch_size" in header else None
    ci = header.index("coin") if "coin" in header else None

    b1, bo, ch, ct = [], [], [], []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        g = to_num(r[gi]) if gi < len(r) else None
        if g is None:
            continue
        if bi is not None and bi < len(r):
            b = to_num(r[bi])
            if b is not None:
                (b1 if b == 1 else bo).append(g)
        if ci is not None and ci < len(r):
            c = r[ci].strip().lower()
            if c == "heads":
                ch.append(g)
            elif c == "tails":
                ct.append(g)

    named = compare("Batch size 1 vs other batch sizes (training bill):",
                    b1, bo, "batch_size=1", "other")
    if ci is None:
        print("No coin column present; coin check skipped.")
        coin = "SAME"
    else:
        coin = compare("Coin check: heads vs tails (training bill):",
                       ch, ct, "heads", "tails")
    if named == "DIFFERENT":
        direction = "lower" if (b1 and bo and statistics.median(b1) < statistics.median(bo)) else "higher"
        print(f"Answer: yes, the data show batch size 1 runs have a {direction} bill than the rest.")
    else:
        print("Answer: no clear difference in bill for batch size 1 versus the rest.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.split(","):
                p = p.strip()
                if p.isdigit():
                    subset.add(int(p))
    run(sys.argv[1], subset)


if __name__ == "__main__":
    main()
