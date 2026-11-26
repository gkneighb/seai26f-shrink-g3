import sys
import json
import math

from ask1 import load, parse_goal

ALPHA = 0.01


def mann_whitney_p(a, b):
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
    z = (abs(u1 - mu) - 0.5) / math.sqrt(var)
    if z < 0:
        z = 0.0
    return math.erfc(z / math.sqrt(2))


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def median(xs):
    s = sorted(xs)
    if not s:
        return float("nan")
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2.0


def compare(name, a, b):
    p = mann_whitney_p(a, b)
    verdict = "DIFFERENT" if p < ALPHA else "SAME"
    print("%s: n=%d vs n=%d, mean %.4f vs %.4f, median %.4f vs %.4f, p=%.4g -> %s"
          % (name, len(a), len(b), mean(a), mean(b), median(a), median(b), p, verdict))
    return verdict


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals = parse_goal(header, rows)

    bi = header.index("batch_size") if "batch_size" in header else None
    ci = header.index("coin") if "coin" in header else None

    a, b = [], []
    ca, cb = [], []
    for i, y in goals:
        r = rows[i]
        if bi is not None and bi < len(r):
            try:
                bs = float(r[bi])
                (a if bs == 1 else b).append(y)
            except ValueError:
                pass
        if ci is not None and ci < len(r):
            c = r[ci].strip().lower()
            if c == "heads":
                ca.append(y)
            elif c == "tails":
                cb.append(y)

    print("Does batch size 1 differ in bill from other batch sizes?")
    named = compare("batch_size=1 vs others", a, b)
    print("Check: coin heads vs tails")
    coin = compare("coin heads vs tails", ca, cb)
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
