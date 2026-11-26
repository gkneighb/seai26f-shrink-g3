import sys
import json
import math
from ask1 import load
from ask2 import to_float, GOAL


def mann_whitney(a, b):
    n1, n2 = len(a), len(b)
    if n1 < 3 or n2 < 3:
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
    r1 = sum(r for r, (_, g) in zip(ranks, allv) if g == 0)
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    var = n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1)))
    if var <= 0:
        return 1.0
    z = (u1 - mu) / math.sqrt(var)
    return math.erfc(abs(z) / math.sqrt(2))


def median(x):
    s = sorted(x)
    m = len(s)
    if m == 0:
        return float("nan")
    return s[m // 2] if m % 2 else (s[m // 2 - 1] + s[m // 2]) / 2


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def compare(label, ga, gb, na, nb):
    p = mann_whitney(ga, gb)
    print(f"{label}: {na} (n={len(ga)}, mean={mean(ga):.4f}, median={median(ga):.4f}) vs "
          f"{nb} (n={len(gb)}, mean={mean(gb):.4f}, median={median(gb):.4f}); "
          f"Mann-Whitney p={p:.4g}")
    return "DIFFERENT" if p < 0.01 else "SAME"


def analyse(header, rows):
    goal = header.index(GOAL)
    bi = header.index("batch_size")
    ci = header.index("coin") if "coin" in header else None
    one, other, heads, tails = [], [], [], []
    for row in rows:
        if len(row) <= goal:
            continue
        y = to_float(row[goal])
        if y is None:
            continue
        b = to_float(row[bi]) if bi < len(row) else None
        if b is not None:
            (one if b == 1 else other).append(y)
        if ci is not None and ci < len(row):
            c = row[ci].strip().lower()
            if c == "heads":
                heads.append(y)
            elif c == "tails":
                tails.append(y)
    named = compare("batch_size=1 vs others", one, other, "batch=1", "others")
    if ci is not None:
        coin = compare("coin heads vs tails", heads, tails, "heads", "tails")
    else:
        coin = "SAME"
        print("no coin column found")
    return named, coin


def main():
    header, rows = load(sys.argv[1])
    named, coin = analyse(header, rows)
    print(f"Batch size 1 vs rest: {named}")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
