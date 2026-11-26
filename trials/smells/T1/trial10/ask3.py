import sys
import csv
import json
from math import lgamma, exp


def lchoose(n, k):
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


def fisher_p(a, n1, b, n2):
    """Two-sided Fisher exact test: a successes of n1 vs b successes of n2."""
    m = a + b
    n = n1 + n2
    if n == 0:
        return 1.0
    denom = lchoose(n, m)

    def lp(k):
        return lchoose(n1, k) + lchoose(n2, m - k) - denom

    lo = max(0, m - n2)
    hi = min(n1, m)
    obs = lp(a)
    total = 0.0
    for k in range(lo, hi + 1):
        v = lp(k)
        if v <= obs + 1e-9:
            total += exp(v)
    return min(1.0, total)


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def load(path, only):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if only:
        rows = [rows[i] for i in only if 0 <= i < len(rows)]
    return rows


def compare(rows, gfun, goals, label_a, label_b, alpha=0.05, min_eff=0.1):
    out = {}
    different = False
    tests = len(goals)
    for g in goals:
        a = [num(r.get(g)) for r in rows if gfun(r) is True]
        b = [num(r.get(g)) for r in rows if gfun(r) is False]
        a = [x for x in a if x is not None]
        b = [x for x in b if x is not None]
        if not a or not b:
            print(f"  {g}: not enough data ({label_a}: {len(a)}, {label_b}: {len(b)})")
            continue
        ka = sum(1 for x in a if x > 0.5)
        kb = sum(1 for x in b if x > 0.5)
        pa, pb = ka / len(a), kb / len(b)
        p = fisher_p(ka, len(a), kb, len(b))
        sig = p < alpha / tests and abs(pa - pb) >= min_eff
        different = different or sig
        print(f"  {g}: {label_a} rate={pa:.3f} (n={len(a)}), {label_b} rate={pb:.3f} (n={len(b)}), "
              f"diff={pa - pb:+.3f}, Fisher p={p:.4g} -> {'differs' if sig else 'no real difference'}")
        out[g] = p
    return different


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    only = []
    for x in sys.argv[2:]:
        try:
            only.append(int(x))
        except ValueError:
            pass
    rows = load(sys.argv[1], only)
    goals = ["Is_LM+", "Is_FE+"]

    def loc_group(r):
        v = num(r.get("LOC_method"))
        if v is None:
            return None
        return v > 50

    print(f"Rows used: {len(rows)}")
    print("Question: methods with LOC_method > 50 vs. all others (smell rates):")
    named = compare(rows, loc_group, goals, ">50", "<=50")

    def coin_group(r):
        c = (r.get("coin") or "").strip().lower()
        if c == "heads":
            return True
        if c == "tails":
            return False
        return None

    print("Check: coin heads vs tails:")
    coin = compare(rows, coin_group, goals, "heads", "tails")

    if named:
        print("Answer: yes, long methods (>50 LOC) have a clearly different smell rate than short ones.")
    else:
        print("Answer: no clear difference in smell rates between methods over 50 LOC and the rest.")
    print("RESULT " + json.dumps({"named": "DIFFERENT" if named else "SAME",
                                  "coin": "DIFFERENT" if coin else "SAME"}))


if __name__ == "__main__":
    main()
