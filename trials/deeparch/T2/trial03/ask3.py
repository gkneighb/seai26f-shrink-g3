import json
import math
import sys
import statistics

from ask1 import load

GOAL = "Aws-theano-"


def to_float(s):
    try:
        v = float(s.strip())
        if math.isnan(v):
            return None
        return v
    except (ValueError, AttributeError):
        return None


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
    r1 = sum(ranks[k] for k in range(n) if allv[k][1] == 0)
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    var = n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1)))
    if var <= 0:
        return 1.0
    diff = abs(u1 - mu)
    z = max(0.0, diff - 0.5) / math.sqrt(var)
    return math.erfc(z / math.sqrt(2))


def compare(name, g1, g2, label1, label2):
    if len(g1) < 3 or len(g2) < 3:
        print(f"{name}: too few rows ({len(g1)} vs {len(g2)}); cannot tell a difference.")
        return "SAME"
    p = mann_whitney_p(g1, g2)
    m1, m2 = statistics.median(g1), statistics.median(g2)
    a1, a2 = statistics.mean(g1), statistics.mean(g2)
    print(f"{name}: {label1} n={len(g1)} median bill {m1:.6g} mean {a1:.6g}; "
          f"{label2} n={len(g2)} median bill {m2:.6g} mean {a2:.6g}; "
          f"Mann-Whitney p={p:.4g}")
    verdict = "DIFFERENT" if p < 0.05 else "SAME"
    print(f"{name}: verdict {verdict}")
    return verdict


def main(argv):
    header, rows = load(argv[1])
    subset = None
    if len(argv) > 2:
        subset = set()
        for a in argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    gi = header.index(GOAL)
    bi = header.index("batch_size") if "batch_size" in header else None
    ci = header.index("coin") if "coin" in header else None

    bs1, bs_other, heads, tails = [], [], [], []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        if gi >= len(r):
            continue
        v = to_float(r[gi]) if r[gi].strip() != "?" else None
        if v is None:
            continue
        if bi is not None and bi < len(r):
            b = to_float(r[bi])
            if b is not None:
                (bs1 if b == 1 else bs_other).append(v)
        if ci is not None and ci < len(r):
            c = r[ci].strip().lower()
            if c == "heads":
                heads.append(v)
            elif c == "tails":
                tails.append(v)

    named = compare("batch_size=1 vs others", bs1, bs_other, "batch_size=1", "others")
    if ci is None:
        print("No coin column found; treating coin check as SAME.")
        coin = "SAME"
    else:
        coin = compare("coin heads vs tails", heads, tails, "heads", "tails")
    if named == "DIFFERENT":
        print("The data says batch size 1 rows have a genuinely different bill.")
    else:
        print("The data does not show a real difference for batch size 1.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv)
