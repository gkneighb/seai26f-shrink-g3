import sys
import json
import math
import random
import statistics

from ask1 import load, to_num

GOAL = "Aws-theano-"


def mann_whitney_p(a, b):
    n1, n2 = len(a), len(b)
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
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
    var = n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1))) if n > 1 else 0.0
    if var <= 0:
        return 1.0
    z = (abs(u - mu) - 0.5) / math.sqrt(var)
    z = max(z, 0.0)
    return math.erfc(z / math.sqrt(2))


def perm_p(a, b, iters=5000, seed=12345):
    rng = random.Random(seed)
    n1 = len(a)
    allv = list(a) + list(b)
    obs = abs(statistics.mean(a) - statistics.mean(b))
    cnt = 0
    for _ in range(iters):
        rng.shuffle(allv)
        d = abs(statistics.mean(allv[:n1]) - statistics.mean(allv[n1:]))
        if d >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (iters + 1)


def compare(label, a, b, name_a, name_b):
    print(f"{label}: {name_a} (n={len(a)}) vs {name_b} (n={len(b)})")
    if len(a) < 3 or len(b) < 3:
        print("  Too few rows in a group to tell; treating as SAME.")
        return "SAME"
    ma, mb = statistics.mean(a), statistics.mean(b)
    da, db = statistics.median(a), statistics.median(b)
    p1 = mann_whitney_p(a, b)
    p2 = perm_p(a, b)
    print(f"  mean bill {ma:.4g} vs {mb:.4g}; median {da:.4g} vs {db:.4g}")
    print(f"  rank-sum p = {p1:.4g}; permutation (mean) p = {p2:.4g}")
    verdict = "DIFFERENT" if (p1 < 0.01 and p2 < 0.01) else "SAME"
    print(f"  Verdict: {verdict}")
    return verdict


def analyze(path, subset=None):
    header, rows = load(path)
    gi = header.index(GOAL) if GOAL in header else len(header) - 1
    bi = header.index("batch_size") if "batch_size" in header else None
    ci = header.index("coin") if "coin" in header else None
    bs_a, bs_b, heads, tails = [], [], [], []
    for n, r in enumerate(rows):
        if subset is not None and n not in subset:
            continue
        if len(r) <= gi:
            continue
        g = to_num(r[gi])
        if g is None:
            continue
        if bi is not None and bi < len(r):
            b = to_num(r[bi])
            if b is not None:
                (bs_a if b == 1 else bs_b).append(g)
        if ci is not None and ci < len(r):
            c = r[ci].strip().lower()
            if c == "heads":
                heads.append(g)
            elif c == "tails":
                tails.append(g)
    named = compare("Batch size", bs_a, bs_b, "batch_size=1", "other batch sizes")
    if ci is None:
        print("Coin check: no coin column; treating as SAME.")
        coin = "SAME"
    else:
        coin = compare("Coin check", heads, tails, "heads", "tails")
    if named == "DIFFERENT":
        print("Answer: the data agrees that batch size 1 runs have a different bill than the rest.")
    else:
        print("Answer: the data does not show a real bill difference for batch size 1.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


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
    analyze(sys.argv[1], subset)


if __name__ == "__main__":
    main()
