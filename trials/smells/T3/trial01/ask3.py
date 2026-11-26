import csv
import sys
import json
import numpy as np


def load(path, rows=None):
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        data = list(r)
    if rows:
        data = [data[i] for i in rows if 0 <= i < len(data)]
    return data


def num(v):
    if v is None:
        return None
    v = v.strip()
    if v == "" or v == "?":
        return None
    try:
        return float(v)
    except ValueError:
        low = v.lower()
        if low in ("true", "yes"):
            return 1.0
        if low in ("false", "no"):
            return 0.0
        return None


def perm_p(a, b, n=5000, seed=0):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    obs = abs(a.mean() - b.mean())
    allv = np.concatenate([a, b])
    na = len(a)
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n):
        p = rng.permutation(allv)
        d = abs(p[:na].mean() - p[na:].mean())
        if d >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n + 1)


def compare(data, groupfn, goals, label):
    g1, g2 = [], []
    for row in data:
        g = groupfn(row)
        if g is None:
            continue
        (g1 if g else g2).append(row)
    print(f"[{label}] group A n={len(g1)}, group B n={len(g2)}")
    if len(g1) < 2 or len(g2) < 2:
        print("  not enough data in one group -> SAME")
        return "SAME"
    alpha = 0.05 / len(goals)
    different = False
    for goal in goals:
        a = [num(r.get(goal)) for r in g1]
        b = [num(r.get(goal)) for r in g2]
        a = [x for x in a if x is not None]
        b = [x for x in b if x is not None]
        if len(a) < 2 or len(b) < 2:
            continue
        p = perm_p(a, b)
        print(f"  {goal}: mean A={np.mean(a):.3f}, mean B={np.mean(b):.3f}, "
              f"diff={np.mean(a)-np.mean(b):+.3f}, p={p:.4f}")
        if p < alpha:
            different = True
    res = "DIFFERENT" if different else "SAME"
    print(f"  verdict: {res}")
    return res


def main():
    path = sys.argv[1]
    rows = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    data = load(path, rows)
    goals = ["Is_LM+", "Is_FE+"]

    def loc_group(r):
        v = num(r.get("LOC_method"))
        if v is None:
            return None
        return v > 50

    print("Question: are methods over 50 LOC (A) different from the rest (B) in smell rate?")
    named = compare(data, loc_group, goals, "LOC>50 vs <=50")
    if named == "DIFFERENT":
        print("Answer: the data supports the senior dev; long methods differ in smell rate.")
    else:
        print("Answer: no reliable difference found; the data does not back the 50-line rule.")

    def coin_group(r):
        c = r.get("coin")
        if c is None:
            return None
        c = c.strip().lower()
        if c == "heads":
            return True
        if c == "tails":
            return False
        return None

    if data and "coin" in data[0]:
        coin = compare(data, coin_group, goals, "coin heads vs tails")
    else:
        coin = "SAME"
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
