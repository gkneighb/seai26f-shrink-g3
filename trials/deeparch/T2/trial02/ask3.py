import sys
import json
import math
import statistics

from ask1 import load, to_num

GOAL = "Aws-theano-"
ALPHA = 0.01


def mann_whitney_p(a, b):
    """Two-sided Mann-Whitney U p-value (normal approx, tie-corrected)."""
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 1.0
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
    r1 = sum(ranks[k] for k in range(n) if allv[k][1] == 0)
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    var = n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1)))
    if var <= 0:
        return 1.0
    diff = abs(u1 - mu) - 0.5
    if diff < 0:
        diff = 0.0
    z = diff / math.sqrt(var)
    return math.erfc(z / math.sqrt(2))


def describe(name, vals):
    if vals:
        print("  %s: n=%d, median %.4g, mean %.4g"
              % (name, len(vals), statistics.median(vals), statistics.fmean(vals)))
    else:
        print("  %s: n=0" % name)


def compare(title, na, a, nb, b):
    print(title)
    describe(na, a)
    describe(nb, b)
    if len(a) < 2 or len(b) < 2:
        print("  Not enough data to compare; calling SAME.")
        return "SAME"
    p = mann_whitney_p(a, b)
    verdict = "DIFFERENT" if p < ALPHA else "SAME"
    print("  Mann-Whitney p-value %.4g -> %s" % (p, verdict))
    return verdict


def run(path, subset=None):
    header, rows = load(path)
    header = [h.strip() for h in header]
    gi = header.index(GOAL)
    bi = header.index("batch_size") if "batch_size" in header else None
    ci = header.index("coin") if "coin" in header else None

    b1, bo, heads, tails = [], [], [], []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        if gi >= len(r):
            continue
        g = to_num(r[gi])
        if g is None:
            continue
        if bi is not None and bi < len(r):
            bs = to_num(r[bi])
            if bs is not None:
                (b1 if bs == 1 else bo).append(g)
        if ci is not None and ci < len(r):
            c = r[ci].strip().lower()
            if c == "heads":
                heads.append(g)
            elif c == "tails":
                tails.append(g)

    named = compare("Training bill: batch_size = 1 vs other batch sizes",
                    "batch_size=1", b1, "other", bo)
    if ci is not None:
        coin = compare("Check: coin = heads vs tails", "heads", heads, "tails", tails)
    else:
        print("No coin column; check skipped.")
        coin = "SAME"
    if named == "DIFFERENT":
        lo = statistics.median(b1) < statistics.median(bo)
        print("Answer: the data agree batch size matters; batch size 1 is %s."
              % ("cheaper" if lo else "more expensive"))
    else:
        print("Answer: no real difference in bill detected for batch size 1.")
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
    run(sys.argv[1], subset)


if __name__ == "__main__":
    main()
