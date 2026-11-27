import sys
import csv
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
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def perm_p(a, b, n=5000, seed=0):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return 1.0
    obs = abs(a.mean() - b.mean())
    allv = np.concatenate([a, b])
    rng = np.random.default_rng(seed)
    k = len(a)
    cnt = 0
    for _ in range(n):
        p = rng.permutation(allv)
        if abs(p[:k].mean() - p[k:].mean()) >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n + 1)


def compare(rows, mask, goals, label_a, label_b):
    verdict = "SAME"
    alpha = 0.05 / len(goals)
    for g in goals:
        a, b = [], []
        for r, m in zip(rows, mask):
            if m is None:
                continue
            v = num(r.get(g))
            if v is None:
                continue
            (a if m else b).append(v)
        if not a or not b:
            print(f"  {g}: not enough data")
            continue
        p = perm_p(a, b)
        print(f"  {g}: {label_a} mean={np.mean(a):.3f} (n={len(a)}), "
              f"{label_b} mean={np.mean(b):.3f} (n={len(b)}), p={p:.4f}")
        if p < alpha:
            verdict = "DIFFERENT"
    return verdict


def main():
    path = sys.argv[1]
    rows_sel = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    rows = load(path, rows_sel)
    goals = ["Is_LM+", "Is_FE+"]

    mask = []
    for r in rows:
        v = num(r.get("LOC_method"))
        mask.append(None if v is None else v > 50)
    print("Smell rates for methods with LOC > 50 vs the rest:")
    named = compare(rows, mask, goals, "LOC>50", "LOC<=50")
    print("Verdict on the 50-line rule:",
          "the data shows a real difference" if named == "DIFFERENT"
          else "no reliable difference")

    coin = {"result": "SAME"}
    cmask = []
    for r in rows:
        c = (r.get("coin") or "").strip().lower()
        cmask.append(True if c == "heads" else False if c == "tails" else None)
    coin_v = "SAME"
    if any(m is not None for m in cmask):
        print("Check: heads vs tails")
        coin_v = compare(rows, cmask, goals, "heads", "tails")
        print("Coin check verdict:", coin_v)

    print("RESULT " + json.dumps({"named": named, "coin": coin_v}))


if __name__ == "__main__":
    main()
