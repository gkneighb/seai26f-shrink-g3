import csv
import json
import math
import sys


def mann_whitney(a, b):
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    n = len(allv)
    r1 = 0.0
    tie = 0.0
    i = 0
    while i < n:
        j = i
        while j < n and allv[j][0] == allv[i][0]:
            j += 1
        t = j - i
        avg = (i + 1 + j) / 2.0
        for k in range(i, j):
            if allv[k][1] == 0:
                r1 += avg
        tie += t ** 3 - t
        i = j
    u1 = r1 - n1 * (n1 + 1) / 2.0
    delta = 2.0 * u1 / (n1 * n2) - 1.0
    mean = n1 * n2 / 2.0
    var = n1 * n2 / 12.0 * ((n + 1) - tie / (n * (n - 1))) if n > 1 else 0
    if var <= 0:
        return delta, 1.0
    z = (u1 - mean) / math.sqrt(var)
    return delta, math.erfc(abs(z) / math.sqrt(2))


def num(s):
    s = (s or "").strip()
    if s == "" or s == "?":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def load(path, rows_sel):
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
    if rows_sel:
        rows = [rows[i] for i in rows_sel if 0 <= i < len(rows)]
    return rows


def compare(rows, split, goals, label):
    ga, gb = [], []
    for r in rows:
        s = split(r)
        if s is None:
            continue
        (ga if s else gb).append(r)
    verdict = False
    print(f"== {label}: group A n={len(ga)}, group B n={len(gb)}")
    for g in goals:
        a = [num(r.get(g)) for r in ga]
        b = [num(r.get(g)) for r in gb]
        a = [v for v in a if v is not None]
        b = [v for v in b if v is not None]
        delta, p = mann_whitney(a, b)
        ma = sum(a) / len(a) if a else float("nan")
        mb = sum(b) / len(b) if b else float("nan")
        diff = p < 0.05 / len(goals) and abs(delta) >= 0.147
        verdict = verdict or diff
        print(f"  {g}: mean A={ma:.4f}, mean B={mb:.4f}, "
              f"Cliff's delta={delta:.3f}, p={p:.4g} -> "
              f"{'different' if diff else 'same'}")
    return "DIFFERENT" if verdict else "SAME"


def main():
    path = sys.argv[1]
    sel = [int(x) for x in sys.argv[2:] if x.lstrip("-").isdigit()]
    rows = load(path, sel)
    goals = ["Is_LM+", "Is_FE+"]

    def loc_split(r):
        v = num(r.get("LOC_method"))
        if v is None:
            return None
        return v > 50

    named = compare(rows, loc_split, goals, "LOC_method > 50 (A) vs <= 50 (B)")

    def coin_split(r):
        c = (r.get("coin") or "").strip().lower()
        if c == "heads":
            return True
        if c == "tails":
            return False
        return None

    if rows and "coin" in rows[0]:
        coin = compare(rows, coin_split, goals, "coin heads (A) vs tails (B)")
    else:
        coin = "SAME"

    print("Answer: the data " + ("supports" if named == "DIFFERENT" else "does not clearly support")
          + " the claim that methods over 50 lines differ in smelliness "
          "(Is_LM+ / Is_FE+) from shorter methods.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
