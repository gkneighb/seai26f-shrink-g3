import sys
import json
import math
from ask1 import load, to_num

GOAL = "Aws-theano-"


def mann_whitney(a, b):
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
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
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    var = n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1)))
    if var <= 0:
        return 1.0
    z = (u1 - mu) / math.sqrt(var)
    return math.erfc(abs(z) / math.sqrt(2))


def median(v):
    s = sorted(v)
    n = len(s)
    if not n:
        return float("nan")
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def compare(name, a, b, alpha=0.01):
    p = mann_whitney(a, b)
    verdict = "DIFFERENT" if p < alpha else "SAME"
    print("%s: group A n=%d median=%.4f mean=%.4f | group B n=%d median=%.4f mean=%.4f | p=%.4g -> %s"
          % (name, len(a), median(a), sum(a) / max(len(a), 1),
             len(b), median(b), sum(b) / max(len(b), 1), p, verdict))
    return verdict


def analyse(path):
    header, rows = load(path)
    gi = header.index(GOAL)
    bi = header.index("batch_size")
    ci = header.index("coin") if "coin" in header else None
    ba, bb, ca, cb = [], [], [], []
    for r in rows:
        if len(r) <= gi:
            continue
        v = to_num(r[gi])
        if v is None:
            continue
        b = to_num(r[bi]) if bi < len(r) else None
        if b is not None:
            (ba if b == 1.0 else bb).append(v)
        if ci is not None and ci < len(r):
            c = r[ci].strip().lower()
            if c == "heads":
                ca.append(v)
            elif c == "tails":
                cb.append(v)
    named = compare("batch_size=1 vs others", ba, bb)
    coin = compare("coin heads vs tails", ca, cb) if ci is not None else "SAME"
    return {"named": named, "coin": coin}


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    res = analyse(sys.argv[1])
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
