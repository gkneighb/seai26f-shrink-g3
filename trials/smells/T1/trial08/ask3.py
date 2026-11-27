import csv
import json
import math
import sys


def load(path, rows=None):
    with open(path, newline="") as f:
        data = list(csv.DictReader(f))
    if rows:
        keep = set(rows)
        data = [r for i, r in enumerate(data) if i in keep]
    return data


def num(v):
    try:
        if v is None or v.strip() == "?":
            return None
        return float(v)
    except ValueError:
        return None


def mann_whitney(a, b):
    """Return (two-sided p, cliff's delta) using normal approx with tie correction."""
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 1.0, 0.0
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    n = n1 + n2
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
    var = n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1))) if n > 1 else 0
    delta = 2 * u1 / (n1 * n2) - 1
    if var <= 0:
        return 1.0, delta
    z = (u1 - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    return p, delta


def compare(data, split, goals, label_a, label_b):
    A, B = [], []
    for r in data:
        g = split(r)
        if g is None:
            continue
        (A if g else B).append(r)
    print(f"  {label_a}: n={len(A)}   {label_b}: n={len(B)}")
    differ = False
    for goal in goals:
        a = [num(r.get(goal)) for r in A]
        b = [num(r.get(goal)) for r in B]
        a = [x for x in a if x is not None]
        b = [x for x in b if x is not None]
        if not a or not b:
            print(f"  {goal}: not enough data")
            continue
        p, d = mann_whitney(a, b)
        ma, mb = sum(a) / len(a), sum(b) / len(b)
        alpha = 0.05 / len(goals)
        sig = p < alpha and abs(d) >= 0.147
        differ = differ or sig
        print(f"  {goal}: mean {label_a}={ma:.4f} vs {label_b}={mb:.4f}, "
              f"p={p:.4g}, cliff_delta={d:.3f} -> {'different' if sig else 'same/noise'}")
    return "DIFFERENT" if differ else "SAME"


def main():
    path = sys.argv[1]
    rows = [int(x) for x in sys.argv[2:] if x.lstrip("-").isdigit()]
    data = load(path, rows or None)
    goals = ["Is_LM+", "Is_FE+"]

    def loc_split(r):
        v = num(r.get("LOC_method"))
        return None if v is None else v > 50

    print("Question: are methods with LOC_method > 50 smellier than the rest?")
    named = compare(data, loc_split, goals, "LOC>50", "LOC<=50")
    print(f"  Verdict: {named}")

    coin = "SAME"
    if data and "coin" in data[0]:
        def coin_split(r):
            c = (r.get("coin") or "").strip().lower()
            if c == "heads":
                return True
            if c == "tails":
                return False
            return None
        print("Check: coin heads vs tails")
        coin = compare(data, coin_split, goals, "heads", "tails")
        print(f"  Verdict: {coin}")

    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
