import sys
import json
import math

from ask1 import load
from ask2 import num, GOAL


def mwu_p(a, b):
    """Two-sided Mann-Whitney U p-value (normal approx, tie-corrected)."""
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 1.0
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b], key=lambda p: p[0])
    n = len(allv)
    ranks = [0.0] * n
    tie = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and allv[j + 1][0] == allv[i][0]:
            j += 1
        r = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[k] = r
        t = j - i + 1
        tie += t ** 3 - t
        i = j + 1
    r1 = sum(r for r, (_, g) in zip(ranks, allv) if g == 0)
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    var = n1 * n2 / 12.0 * ((n + 1) - tie / (n * (n - 1)))
    if var <= 0:
        return 1.0
    z = (abs(u1 - mu) - 0.5) / math.sqrt(var)
    z = max(z, 0.0)
    return math.erfc(z / math.sqrt(2))


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def median(x):
    if not x:
        return float("nan")
    s = sorted(x)
    return s[len(s) // 2]


def compare(name, a, b):
    p = mwu_p(a, b)
    verdict = "DIFFERENT" if p < 0.01 else "SAME"
    print("%s: n=%d vs n=%d | mean %.4g vs %.4g | median %.4g vs %.4g | p=%.3g -> %s"
          % (name, len(a), len(b), mean(a), mean(b), median(a), median(b), p, verdict))
    return verdict


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gi = header.index(GOAL)
    bi = header.index("batch_size") if "batch_size" in header else None
    ci = header.index("coin") if "coin" in header else None

    g1, g2, h, t = [], [], [], []
    for r in rows:
        if len(r) <= gi:
            continue
        y = num(r[gi])
        if y is None:
            continue
        if bi is not None and len(r) > bi:
            b = num(r[bi])
            if b is not None:
                (g1 if b == 1 else g2).append(y)
        if ci is not None and len(r) > ci:
            c = r[ci].strip().lower()
            if c == "heads":
                h.append(y)
            elif c == "tails":
                t.append(y)

    named = compare("batch_size==1 vs other", g1, g2)
    coin = compare("coin heads vs tails", h, t)
    print("Batch size 1 %s from the rest in training bill."
          % ("really differs" if named == "DIFFERENT" else "does not clearly differ"))
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
