import csv
import sys
import json
import math


def load(path, rows_filter=None):
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
    if rows_filter is not None:
        keep = set(rows_filter)
        rows = [r for i, r in enumerate(rows) if i in keep]
    return rows


def num(v):
    if v is None:
        return None
    v = v.strip()
    if v == "" or v == "?":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def mann_whitney(a, b):
    """Return (two-sided p, cliff's delta) using normal approx with tie correction."""
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 1.0, 0.0
    allv = sorted([(x, 0) for x in a] + [(x, 1) for x in b])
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
    delta = 2.0 * u1 / (n1 * n2) - 1.0
    mu = n1 * n2 / 2.0
    var = n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1))) if n > 1 else 0
    if var <= 0:
        return 1.0, delta
    z = (abs(u1 - mu) - 0.5) / math.sqrt(var)
    z = max(z, 0.0)
    p = math.erfc(z / math.sqrt(2))
    return p, delta


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def compare(rows, split, goals, label, ga, gb):
    """split(row) -> 0 for group A, 1 for group B, None to skip."""
    verdict = "SAME"
    print(f"\n== {label} ==")
    A = []
    B = []
    for r in rows:
        s = split(r)
        if s == 0:
            A.append(r)
        elif s == 1:
            B.append(r)
    print(f"{ga}: n={len(A)}   {gb}: n={len(B)}")
    if len(A) < 2 or len(B) < 2:
        print("Not enough rows in a group to compare.")
        return verdict
    alpha = 0.05 / max(1, len(goals))
    for g in goals:
        a = [v for v in (num(r.get(g)) for r in A) if v is not None]
        b = [v for v in (num(r.get(g)) for r in B) if v is not None]
        p, d = mann_whitney(a, b)
        diff = abs(d) >= 0.147 and p < alpha
        if diff:
            verdict = "DIFFERENT"
        print(f"  {g}: mean {ga}={mean(a):.3f}, mean {gb}={mean(b):.3f}, "
              f"p={p:.4g}, cliff_delta={d:.3f} -> {'differs' if diff else 'no real difference'}")
    print(f"Verdict: {verdict}")
    return verdict


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    rf = None
    if len(sys.argv) > 2:
        try:
            rf = [int(x) for x in sys.argv[2:]]
        except ValueError:
            rf = None
    rows = load(sys.argv[1], rf)
    goals = ["Is_LM+", "Is_FE+"]

    def loc_split(r):
        v = num(r.get("LOC_method"))
        if v is None:
            return None
        return 0 if v > 50 else 1

    named = compare(rows, loc_split, goals, "LOC_method > 50 vs <= 50",
                    "LOC>50", "LOC<=50")

    def coin_split(r):
        c = (r.get("coin") or "").strip().lower()
        if c == "heads":
            return 0
        if c == "tails":
            return 1
        return None

    coin = compare(rows, coin_split, goals, "coin check: heads vs tails",
                   "heads", "tails")

    print("\nAnswer: the data is " +
          ("with the senior dev: methods over 50 LOC differ in smell rates."
           if named == "DIFFERENT"
           else "not clearly with the senior dev: no reliable difference in smell rates."))
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
