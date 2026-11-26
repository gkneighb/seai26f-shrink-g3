import sys
import json
import random

from ask1 import load
from ask2 import to_num, GOALS


def perm_p(a, b, iters=2000, seed=1):
    if not a or not b:
        return 1.0
    na = len(a)
    obs = abs(sum(a) / na - sum(b) / len(b))
    allv = a + b
    n = len(allv)
    tot = sum(allv)
    rnd = random.Random(seed)
    hit = 0
    for _ in range(iters):
        rnd.shuffle(allv)
        s = sum(allv[:na])
        d = abs(s / na - (tot - s) / (n - na))
        if d >= obs - 1e-12:
            hit += 1
    return (hit + 1) / (iters + 1)


def compare(rows, in_group, label_a, label_b):
    verdict = "SAME"
    alpha = 0.05 / len(GOALS)
    for g in GOALS:
        a, b = [], []
        for r in rows:
            grp = in_group(r)
            v = to_num(r.get(g))
            if grp is None or v is None:
                continue
            (a if grp else b).append(v)
        p = perm_p(a, b)
        ma = sum(a) / len(a) if a else float("nan")
        mb = sum(b) / len(b) if b else float("nan")
        print(f"  {g}: {label_a} rate={ma:.3f} (n={len(a)}), "
              f"{label_b} rate={mb:.3f} (n={len(b)}), p={p:.4f}")
        if p < alpha:
            verdict = "DIFFERENT"
    return verdict


def loc_group(r):
    v = to_num(r.get("LOC_method"))
    if v is None:
        return None
    return v > 50


def coin_group(r):
    c = str(r.get("coin", "")).strip().lower()
    if c == "heads":
        return True
    if c == "tails":
        return False
    return None


def main():
    rows = load(sys.argv[1])
    print("Is the data with the senior dev? Methods with LOC > 50 vs the rest:")
    named = compare(rows, loc_group, "LOC>50", "LOC<=50")
    print(f"  Verdict: {named}")
    print("Check: coin = heads vs tails:")
    coin = compare(rows, coin_group, "heads", "tails")
    print(f"  Verdict: {coin}")
    if named == "DIFFERENT":
        print("Methods over 50 lines differ in smell rates from the others, so the data supports him.")
    else:
        print("No reliable difference in smell rates; the data does not back the 50-line rule.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
