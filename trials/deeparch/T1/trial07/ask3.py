import sys
import csv
import json
import math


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
    r1 = sum(ranks[k] for k in range(n) if allv[k][1] == 0)
    u = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    var = n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1)))
    if var <= 0:
        return 1.0
    z = (abs(u - mu) - 0.5) / math.sqrt(var)
    z = max(z, 0.0)
    return math.erfc(z / math.sqrt(2))


def welch_p(a, b):
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 1.0
    m1, m2 = sum(a) / n1, sum(b) / n2
    v1 = sum((x - m1) ** 2 for x in a) / (n1 - 1)
    v2 = sum((x - m2) ** 2 for x in b) / (n2 - 1)
    se = math.sqrt(v1 / n1 + v2 / n2)
    if se == 0:
        return 1.0 if m1 == m2 else 0.0
    z = abs(m1 - m2) / se
    return math.erfc(z / math.sqrt(2))


def decide(a, b, alpha=0.01):
    if len(a) < 3 or len(b) < 3:
        return "SAME", 1.0, 1.0
    p1 = mann_whitney_p(a, b)
    p2 = welch_p(a, b)
    verdict = "DIFFERENT" if (p1 < alpha and p2 < alpha * 5) or min(p1, p2) < alpha / 10 else "SAME"
    return verdict, p1, p2


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def median(x):
    if not x:
        return float("nan")
    s = sorted(x)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def load(path, keep):
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        rows = []
        for i, r in enumerate(rd):
            if keep is not None and i not in keep:
                continue
            rows.append(r)
    return rows


def tofloat(s):
    try:
        if s is None or s.strip() in ("?", ""):
            return None
        return float(s)
    except ValueError:
        return None


def main():
    path = sys.argv[1]
    keep = None
    if len(sys.argv) > 2:
        keep = set()
        for t in sys.argv[2:]:
            for p in t.replace(",", " ").split():
                try:
                    keep.add(int(p))
                except ValueError:
                    pass
    rows = load(path, keep)
    goal = "Aws-theano-"

    g1, g2 = [], []
    c1, c2 = [], []
    for r in rows:
        y = tofloat(r.get(goal))
        if y is None:
            continue
        b = tofloat(r.get("batch_size"))
        if b is not None:
            (g1 if b == 1 else g2).append(y)
        coin = (r.get("coin") or "").strip().lower()
        if coin == "heads":
            c1.append(y)
        elif coin == "tails":
            c2.append(y)

    v, p1, p2 = decide(g1, g2)
    print("Bill (%s), lower is better" % goal)
    print("batch_size == 1: n=%d mean=%.4g median=%.4g" % (len(g1), mean(g1), median(g1)))
    print("batch_size != 1: n=%d mean=%.4g median=%.4g" % (len(g2), mean(g2), median(g2)))
    print("Rank test p=%.4g, Welch p=%.4g -> %s" % (p1, p2, v))
    if v == "DIFFERENT":
        print("Yes: the data agree that batch size 1 changes the bill.")
    else:
        print("No clear evidence that batch size 1 changes the bill; any gap looks like noise.")

    cv, cp1, cp2 = decide(c1, c2)
    print("Check coin heads (n=%d) vs tails (n=%d): rank p=%.4g, Welch p=%.4g -> %s"
          % (len(c1), len(c2), cp1, cp2, cv))

    print("RESULT " + json.dumps({"named": v, "coin": cv}))


if __name__ == "__main__":
    main()
