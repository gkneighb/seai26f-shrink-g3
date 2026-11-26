import csv
import sys
import json
import math


def load(path, only_rows=None):
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
    if only_rows is not None:
        keep = set(only_rows)
        rows = [r for i, r in enumerate(rows) if i in keep]
    return rows


def num(v):
    try:
        if v is None or v.strip() == "?":
            return None
        return float(v)
    except ValueError:
        return None


def compare(a, b):
    """a, b: lists of 0/1. Two-proportion z-test and Cohen's h."""
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return None
    p1, p2 = sum(a) / n1, sum(b) / n2
    pp = (sum(a) + sum(b)) / (n1 + n2)
    se = math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    if se == 0:
        p = 1.0 if p1 == p2 else 0.0
    else:
        z = (p1 - p2) / se
        p = math.erfc(abs(z) / math.sqrt(2))
    h = 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))
    return {"n1": n1, "n2": n2, "rate1": p1, "rate2": p2, "p": p, "h": abs(h)}


def analyse(rows, splitter, goals, label1, label2):
    g1 = [r for r in rows if splitter(r) is True]
    g2 = [r for r in rows if splitter(r) is False]
    verdict = "SAME"
    for g in goals:
        a = [num(r.get(g)) for r in g1]
        b = [num(r.get(g)) for r in g2]
        a = [1 if x and x > 0 else 0 for x in a if x is not None]
        b = [1 if x and x > 0 else 0 for x in b if x is not None]
        res = compare(a, b)
        if res is None:
            print(f"  {g}: not enough data")
            continue
        sig = res["p"] < 0.05 / len(goals) and res["h"] >= 0.2
        if sig:
            verdict = "DIFFERENT"
        print(f"  {g}: {label1} rate={res['rate1']:.3f} (n={res['n1']}), "
              f"{label2} rate={res['rate2']:.3f} (n={res['n2']}), "
              f"p={res['p']:.4g}, effect h={res['h']:.2f} -> "
              f"{'differ' if sig else 'no real difference'}")
    return verdict


def main():
    path = sys.argv[1]
    only = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    rows = load(path, only)
    goals = ["Is_LM+", "Is_FE+"]

    def loc_split(r):
        v = num(r.get("LOC_method"))
        if v is None:
            return None
        return v > 50

    print("Methods with LOC > 50 vs. the rest:")
    named = analyse(rows, loc_split, goals, "LOC>50", "LOC<=50")

    coin = "SAME"
    if rows and "coin" in rows[0]:
        def coin_split(r):
            c = (r.get("coin") or "").strip().lower()
            if c == "heads":
                return True
            if c == "tails":
                return False
            return None
        print("Check: coin heads vs. tails:")
        coin = analyse(rows, coin_split, goals, "heads", "tails")

    if named == "DIFFERENT":
        print("Answer: the data supports the senior dev: long methods (>50 LOC) differ in smell rate.")
    else:
        print("Answer: the data does not show a real difference for the 50-line rule.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
