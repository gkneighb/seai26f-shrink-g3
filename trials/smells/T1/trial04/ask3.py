import csv
import json
import math
import sys

GOALS = ["Is_LM+", "Is_FE+"]
ALPHA = 0.05 / len(GOALS)   # Bonferroni across the two goals
MIN_H = 0.2                 # Cohen's h: smallest effect worth calling real


def num(v):
    try:
        v = v.strip()
        if v == "?" or v == "":
            return None
        return float(v)
    except Exception:
        return None


def load(path, keep):
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        rows = []
        for i, r in enumerate(rd):
            if keep is None or i in keep:
                rows.append(r)
    return rows


def compare(a, b):
    """a, b: lists of 0/1 values. Two-proportion z-test plus Cohen's h."""
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return {"n1": n1, "n2": n2, "p": 1.0, "h": 0.0, "r1": None, "r2": None}
    p1, p2 = sum(a) / n1, sum(b) / n2
    pool = (sum(a) + sum(b)) / (n1 + n2)
    se = math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    if se == 0:
        p = 1.0 if p1 == p2 else 0.0
    else:
        z = (p1 - p2) / se
        p = math.erfc(abs(z) / math.sqrt(2))
    h = 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))
    return {"n1": n1, "n2": n2, "p": p, "h": abs(h), "r1": p1, "r2": p2}


def judge(rows, test, label1, label2, title):
    g1 = [r for r in rows if test(r) is True]
    g2 = [r for r in rows if test(r) is False]
    print(f"== {title}: {label1} (n={len(g1)}) vs {label2} (n={len(g2)})")
    different = False
    for g in GOALS:
        a = [num(r.get(g, "?")) for r in g1]
        b = [num(r.get(g, "?")) for r in g2]
        a = [1.0 if x and x > 0 else 0.0 for x in a if x is not None]
        b = [1.0 if x and x > 0 else 0.0 for x in b if x is not None]
        res = compare(a, b)
        if res["r1"] is None:
            print(f"  {g}: not enough data")
            continue
        sig = res["p"] < ALPHA and res["h"] >= MIN_H
        different = different or sig
        print(f"  {g}: rate {label1}={res['r1']:.3f} vs {label2}={res['r2']:.3f}, "
              f"p={res['p']:.4g}, effect h={res['h']:.3f} -> "
              f"{'differ' if sig else 'no real difference'}")
    return "DIFFERENT" if different else "SAME"


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    keep = None
    if len(sys.argv) > 2:
        keep = set()
        for t in sys.argv[2:]:
            for part in t.replace(",", " ").split():
                try:
                    keep.add(int(part))
                except ValueError:
                    pass
    rows = load(sys.argv[1], keep)

    def loc_test(r):
        v = num(r.get("LOC_method", "?"))
        if v is None:
            return None
        return v > 50

    named = judge(rows, loc_test, "LOC>50", "LOC<=50", "Senior dev's rule")

    def coin_test(r):
        c = (r.get("coin") or "").strip().lower()
        if c == "heads":
            return True
        if c == "tails":
            return False
        return None

    if rows and "coin" in rows[0]:
        coin = judge(rows, coin_test, "heads", "tails", "Coin check")
    else:
        coin = "SAME"

    if named == "DIFFERENT":
        print("Answer: the data supports the senior dev - methods over 50 lines "
              "differ in smell rates from shorter ones.")
    else:
        print("Answer: the data does not show a real difference for methods over 50 lines.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
