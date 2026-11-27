import csv
import json
import math
import random
import sys

GOALS = ["Is_LM+", "Is_FE+"]
PERMS = 2000
ALPHA = 0.05


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load(path, only_rows=None):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if only_rows:
        keep = set(only_rows)
        rows = [r for i, r in enumerate(rows) if i in keep]
    return rows


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def cohen_d(a, b):
    if len(a) < 2 or len(b) < 2:
        return 0.0
    ma, mb = mean(a), mean(b)
    va = sum((x - ma) ** 2 for x in a) / (len(a) - 1)
    vb = sum((x - mb) ** 2 for x in b) / (len(b) - 1)
    sp = math.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2))
    if sp == 0:
        return 0.0 if ma == mb else float("inf")
    return (ma - mb) / sp


def perm_p(a, b, seed=1):
    if not a or not b:
        return 1.0
    rng = random.Random(seed)
    obs = abs(mean(a) - mean(b))
    pool = a + b
    n1 = len(a)
    n = len(pool)
    tot = sum(pool)
    count = 0
    for _ in range(PERMS):
        rng.shuffle(pool)
        s = sum(pool[:n1])
        d = abs(s / n1 - (tot - s) / (n - n1))
        if d >= obs - 1e-12:
            count += 1
    return (count + 1) / (PERMS + 1)


def compare(groupA, groupB, label_a, label_b):
    """groupA/groupB: lists of row dicts. Returns SAME/DIFFERENT."""
    verdict = "SAME"
    for g in GOALS:
        a = [num(r.get(g)) for r in groupA]
        b = [num(r.get(g)) for r in groupB]
        a = [x for x in a if x is not None]
        b = [x for x in b if x is not None]
        p = perm_p(a, b)
        d = cohen_d(a, b)
        print("  %s: %s mean=%.3f (n=%d) vs %s mean=%.3f (n=%d), d=%.2f, p=%.4f"
              % (g, label_a, mean(a), len(a), label_b, mean(b), len(b), d, p))
        if p < ALPHA / len(GOALS) and abs(d) >= 0.2:
            verdict = "DIFFERENT"
    return verdict


def analyse(path, only_rows=None):
    rows = load(path, only_rows)
    big, small = [], []
    for r in rows:
        loc = num(r.get("LOC_method"))
        if loc is None:
            continue
        (big if loc > 50 else small).append(r)
    print("Methods over 50 lines vs. 50 lines or fewer:")
    named = compare(big, small, "LOC>50", "LOC<=50")
    heads = [r for r in rows if (r.get("coin") or "").strip().lower() == "heads"]
    tails = [r for r in rows if (r.get("coin") or "").strip().lower() == "tails"]
    print("Check: coin=heads vs coin=tails:")
    if heads and tails:
        coin = compare(heads, tails, "heads", "tails")
    else:
        print("  no coin column")
        coin = "SAME"
    if named == "DIFFERENT":
        print("Answer: the data supports the senior dev: methods over 50 lines differ in smell rate.")
    else:
        print("Answer: the data does not show a real difference for the 50-line rule.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    only = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    analyse(sys.argv[1], only)


if __name__ == "__main__":
    main()
