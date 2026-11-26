import sys
import json
import math

from ask1 import load, to_num

GOAL = "Aws-theano-"


def mann_whitney_p(a, b):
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
    r1 = sum(r for r, (v, g) in zip(ranks, allv) if g == 0)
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


def median(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return float("nan")
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def compare(name, a, b, label_a, label_b):
    p = mann_whitney_p(a, b)
    verdict = "DIFFERENT" if p < 0.01 else "SAME"
    print(f"{name}: {label_a} n={len(a)} mean={mean(a):.4f} median={median(a):.4f}; "
          f"{label_b} n={len(b)} mean={mean(b):.4f} median={median(b):.4f}")
    print(f"  Mann-Whitney p-value = {p:.4g} -> {verdict}")
    return verdict


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    gi = header.index(GOAL)
    bi = header.index("batch_size") if "batch_size" in header else None
    ci = header.index("coin") if "coin" in header else None

    one, other = [], []
    heads, tails = [], []
    for r in rows:
        if len(r) <= gi:
            continue
        y = to_num(r[gi])
        if y is None:
            continue
        if bi is not None and bi < len(r):
            b = to_num(r[bi])
            if b is not None:
                (one if b == 1 else other).append(y)
        if ci is not None and ci < len(r):
            c = r[ci].strip().lower()
            if c == "heads":
                heads.append(y)
            elif c == "tails":
                tails.append(y)

    named = compare("batch_size 1 vs others", one, other, "batch=1", "other")
    if ci is not None:
        coin = compare("coin heads vs tails", heads, tails, "heads", "tails")
    else:
        coin = "SAME"
        print("No coin column found.")
    if named == "DIFFERENT":
        d = "cheaper" if mean(one) < mean(other) else "more expensive"
        print(f"Answer: yes, batch size 1 rows are {d} on average.")
    else:
        print("Answer: no clear difference in bill for batch size 1.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
