import csv
import json
import math
import sys


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(path, keep=None):
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        rows = []
        for i, r in enumerate(rd):
            if keep is None or i in keep:
                rows.append(r)
    return rows


def mwu(a, b):
    """Mann-Whitney U with tie correction. Returns (p, cliff_delta)."""
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 1.0, 0.0
    allv = sorted([(x, 0) for x in a] + [(x, 1) for x in b])
    n = len(allv)
    ranks_sum1 = 0.0
    tie_term = 0.0
    i = 0
    while i < n:
        j = i
        while j < n and allv[j][0] == allv[i][0]:
            j += 1
        t = j - i
        avg = (i + 1 + j) / 2.0
        for k in range(i, j):
            if allv[k][1] == 0:
                ranks_sum1 += avg
        tie_term += t ** 3 - t
        i = j
    u1 = ranks_sum1 - n1 * (n1 + 1) / 2.0
    delta = 2.0 * u1 / (n1 * n2) - 1.0
    mu = n1 * n2 / 2.0
    var = n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1))) if n > 1 else 0
    if var <= 0:
        return 1.0, delta
    z = (u1 - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    return p, delta


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def compare(rows, split, goals, label, gname1, gname2):
    g1, g2 = [], []
    for r in rows:
        s = split(r)
        if s is None:
            continue
        (g1 if s else g2).append(r)
    print(f"\n== {label}: {gname1} (n={len(g1)}) vs {gname2} (n={len(g2)}) ==")
    alpha = 0.05 / len(goals)
    different = False
    for g in goals:
        a = [num(r.get(g)) for r in g1]
        b = [num(r.get(g)) for r in g2]
        a = [x for x in a if x is not None]
        b = [x for x in b if x is not None]
        if len(a) < 2 or len(b) < 2:
            print(f"{g}: not enough data")
            continue
        p, d = mwu(a, b)
        sig = p < alpha and abs(d) >= 0.147
        different = different or sig
        print(f"{g}: mean {gname1}={mean(a):.4f}, mean {gname2}={mean(b):.4f}, "
              f"p={p:.4g}, cliff_delta={d:.3f} -> {'differs' if sig else 'no real difference'}")
    return "DIFFERENT" if different else "SAME"


def main():
    path = sys.argv[1]
    keep = None
    if len(sys.argv) > 2:
        keep = set()
        for t in sys.argv[2:]:
            try:
                keep.add(int(t))
            except ValueError:
                pass
    rows = load(path, keep)
    goals = ["Is_LM+", "Is_FE+"]

    def loc_split(r):
        v = num(r.get("LOC_method"))
        return None if v is None else v > 50

    def coin_split(r):
        c = (r.get("coin") or "").strip().lower()
        if c == "heads":
            return True
        if c == "tails":
            return False
        return None

    named = compare(rows, loc_split, goals, "LOC_method > 50 vs <= 50",
                    "LOC>50", "LOC<=50")
    coin = compare(rows, coin_split, goals, "coin check", "heads", "tails")

    print("\nAnswer: methods over 50 lines are "
          + ("" if named == "DIFFERENT" else "not ")
          + "reliably different in smell rates than shorter ones in this data.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
